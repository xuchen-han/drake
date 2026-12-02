#include "drake/multibody/contact_solvers/icf/joint_friction_constraints_pool.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <gtest/gtest.h>

#include "drake/common/extract_double.h"
#include "drake/common/test_utilities/eigen_matrix_compare.h"
#include "drake/common/test_utilities/limit_malloc.h"
#include "drake/math/autodiff_gradient.h"
#include "drake/multibody/contact_solvers/icf/icf_data.h"
#include "drake/multibody/contact_solvers/icf/icf_hessian.h"
#include "drake/multibody/contact_solvers/icf/icf_model.h"
#include "drake/multibody/contact_solvers/icf/icf_search_direction_data.h"
#include "drake/multibody/contact_solvers/icf/test_utilities/icf_model_test_helpers.h"
#include "drake/multibody/plant/slicing_and_indexing.h"

using Eigen::MatrixXd;
using Eigen::VectorXd;

namespace drake {
namespace multibody {
namespace contact_solvers {
namespace icf {
namespace internal {
namespace {

using multibody::internal::SelectRows;

constexpr double kEpsilon = std::numeric_limits<double>::epsilon();
constexpr double kSigma = JointFrictionConstraintsPool<double>::kSigma;

// Velocities at which we evaluate the constraints, of size 18 to fit the model
// made by MakeUnconstrainedModel(). All are non-zero.
VectorXd MakeVelocities() {
  return VectorXd::LinSpaced(18, -1.0, 1.0) + VectorXd::Constant(18, 0.01);
}

// A friction constraint on a DoF, given by the clique and the clique-local DoF
// index. The friction ratio is the ratio of the friction bound to the bound at
// which the DoF changes from stiction to sliding, at the velocities of
// MakeVelocities() and the initial time step. The DoF sticks if the ratio is
// greater than one.
struct FrictionSpec {
  int clique{};
  int dof{};
  double friction_ratio{};
};

// The constraints added by AddJointFrictionConstraints(). Three constraints act
// on clique 1, and they are not next to each other in the pool.
const std::vector<FrictionSpec>& friction_specs() {
  static const std::vector<FrictionSpec> specs{
      {.clique = 1, .dof = 2, .friction_ratio = 1.5},
      {.clique = 1, .dof = 4, .friction_ratio = 0.5},
      {.clique = 2, .dof = 0, .friction_ratio = 3.0},
      {.clique = 0, .dof = 5, .friction_ratio = 0.5},
      {.clique = 1, .dof = 0, .friction_ratio = 3.0}};
  return specs;
}

// Returns the regularization R = σ⋅w, with w = 1/Aᵢᵢ, for the given DoF.
template <typename T>
double CalcR(const IcfModel<T>& model, int clique, int dof) {
  return kSigma / ExtractDoubleOrThrow(model.A(clique)(dof, dof));
}

// Adds the joint friction constraints of friction_specs() to the given model.
// Returns the friction bounds.
template <typename T>
std::vector<double> AddJointFrictionConstraints(IcfModel<T>* model) {
  const VectorXd v = MakeVelocities();
  const double dt = ExtractDoubleOrThrow(model->time_step());
  JointFrictionConstraintsPool<T>& pool =
      model->joint_friction_constraints_pool();
  pool.Resize(ssize(friction_specs()));
  std::vector<double> frictions;
  for (int k = 0; k < ssize(friction_specs()); ++k) {
    const FrictionSpec& spec = friction_specs()[k];
    const double vk = v(model->clique_starts()[spec.clique] + spec.dof);
    const double R = CalcR(*model, spec.clique, spec.dof);
    // The DoF sticks if |v| ≤ R⋅δt⋅τ_c.
    const double friction_at_transition = std::abs(vk) / (R * dt);
    const double friction = spec.friction_ratio * friction_at_transition;
    pool.Set(k, spec.clique, spec.dof, friction);
    frictions.push_back(friction);
  }
  return frictions;
}

// Undo the floating body annotation, so that the tests can lock some DoFs of a
// clique.
void UndoFloatingBodyAnnotation(IcfModel<double>* model) {
  std::unique_ptr<IcfParameters<double>> params = model->ReleaseParameters();
  params->body_is_floating = {0, 0, 0, 0};
  model->ResetParameters(std::move(params));
}

// Each test runs with and without islands. With islands, each clique is its own
// island.
template <typename T>
class JointFrictionConstraintsPoolTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    MakeUnconstrainedModel(&model_);
    std::unique_ptr<IcfParameters<T>> params = model_.ReleaseParameters();
    params->use_islands = GetParam();
    model_.ResetParameters(std::move(params));
  }

  IcfModel<T> model_;
};

using JointFrictionConstraintsPoolTestD =
    JointFrictionConstraintsPoolTest<double>;
using JointFrictionConstraintsPoolTestAd =
    JointFrictionConstraintsPoolTest<AutoDiffXd>;

/* Checks that model.CalcData does not incur any heap allocations on a problem
with joint friction constraints. */
TEST_P(JointFrictionConstraintsPoolTestD, LimitMallocOnCalcData) {
  IcfModel<double>& model = model_;
  AddJointFrictionConstraints(&model);
  EXPECT_EQ(model.num_joint_friction_constraints(), 5);
  EXPECT_EQ(model.num_constraints(), 5);
  model.SetSparsityPattern();
  EXPECT_EQ(model.partition().num_islands(), GetParam() ? 3 : 1);

  IcfData<double> data;
  model.ResizeData(&data);
  EXPECT_EQ(data.joint_friction_constraints_data().num_constraints(), 5);

  const VectorXd v = MakeVelocities();
  {
    drake::test::LimitMalloc guard;
    model.CalcAllData(v, &data);
  }

  // Updating the Hessian should not cause any new allocations either.
  for (int i = 0; i < model.partition().num_islands(); ++i) {
    std::unique_ptr<IcfHessian<double>> hessian = model.MakeHessian(i, data);
    {
      drake::test::LimitMalloc guard;
      model.UpdateHessian(i, data, hessian.get());
    }
  }
}

/* Checks that pool.ReduceInto does not incur any heap allocations. */
TEST_P(JointFrictionConstraintsPoolTestD, LimitMallocOnReduceInto) {
  IcfModel<double>& model = model_;
  AddJointFrictionConstraints(&model);

  IcfModel<double> reduced_model;
  ReducedMapping mapping;

  // Do a not-smaller reduction to allocate memory in the reduced model.
  MakeModelReducible(&model, /* dofs_to_remove = */ {});
  model.ReduceInto(&reduced_model, &mapping);

  // Given prior allocation of a big enough model, the constraint pool
  // reduction does not allocate.
  {
    drake::test::LimitMalloc guard;
    model.joint_friction_constraints_pool().ReduceInto(
        mapping, &reduced_model.joint_friction_constraints_pool());
  }
}

/* Verifies that the joint friction constraints produce correct impulses, and
that the gradient, Hessian and cost along a line are consistent with the cost,
both in stiction and in sliding. */
TEST_P(JointFrictionConstraintsPoolTestAd, Data) {
  IcfModel<AutoDiffXd>& model = model_;
  EXPECT_EQ(model.num_joint_friction_constraints(), 0);

  const std::vector<double> frictions = AddJointFrictionConstraints(&model);
  EXPECT_EQ(model.num_joint_friction_constraints(), 5);
  EXPECT_EQ(model.num_constraints(), 5);
  model.SetSparsityPattern();

  IcfData<AutoDiffXd> data;
  model.ResizeData(&data);
  EXPECT_EQ(data.joint_friction_constraints_data().num_constraints(), 5);

  const int nv = model.num_velocities();
  const VectorXd v_value = MakeVelocities();
  VectorX<AutoDiffXd> v(nv);
  math::InitializeAutoDiff(v_value, &v);
  model.CalcAllData(v, &data);

  const double dt = model.time_step().value();
  const JointFrictionConstraintsDataPool<AutoDiffXd>& friction_data =
      data.joint_friction_constraints_data();
  ASSERT_EQ(friction_data.num_constraints(), 5);

  // Expected impulses γ = clamp(−v/R, −δt⋅τ_c, δt⋅τ_c), and Hessians.
  VectorXd tau_expected = VectorXd::Zero(nv);
  for (int k = 0; k < 5; ++k) {
    SCOPED_TRACE(fmt::format("constraint {}", k));
    const FrictionSpec& spec = friction_specs()[k];
    const int i = model.clique_starts()[spec.clique] + spec.dof;
    const double R = CalcR(model, spec.clique, spec.dof);
    const double gamma_max = dt * frictions[k];
    const bool sticks = spec.friction_ratio > 1.0;
    const double gamma_expected =
        sticks ? -v_value(i) / R : -gamma_max * (v_value(i) > 0 ? 1.0 : -1.0);
    const double G_expected = sticks ? 1.0 / R : 0.0;
    EXPECT_NEAR(friction_data.gamma(k).value(), gamma_expected,
                4 * kEpsilon * std::abs(gamma_expected));
    EXPECT_NEAR(friction_data.G(k).value(), G_expected,
                4 * kEpsilon * G_expected);
    tau_expected(i) += gamma_expected;
  }

  // The impulse is the negative gradient of the cost.
  const VectorXd cost_gradient = friction_data.ComputeCost().derivatives();
  EXPECT_TRUE(CompareMatrices(-cost_gradient, tau_expected,
                              10 * kEpsilon * tau_expected.norm(),
                              MatrixCompareType::absolute));

  // The Hessian is the derivative of the gradient. This includes the
  // contributions of all three constraints on clique 1.
  std::vector<IcfHessian<AutoDiffXd>> island_hessians;
  for (int i = 0; i < model.partition().num_islands(); ++i) {
    island_hessians.emplace_back(*model.MakeHessian(i, data));
  }
  auto hessian = CombineSubHessians(model.sparsity_pattern(), model.partition(),
                                    island_hessians);
  const MatrixXd hessian_value = math::ExtractValue(hessian->MakeDenseMatrix());
  const MatrixXd gradient_derivatives = math::ExtractGradient(data.gradient());
  EXPECT_TRUE(CompareMatrices(hessian_value, gradient_derivatives,
                              10 * kEpsilon * hessian_value.norm(),
                              MatrixCompareType::absolute));

  // Check that CalcCostAlongLine works for joint friction constraints.
  const VectorX<AutoDiffXd> w =
      VectorX<AutoDiffXd>::LinSpaced(nv, 0.1, -0.2);  // Arbitrary direction.
  const int num_islands = model.partition().num_islands();
  std::vector<IcfSearchDirectionData<AutoDiffXd>> search_data(num_islands);
  const VectorX<AutoDiffXd> v_constant = v_value;
  model.CalcAllData(v_constant, &data);
  for (int i = 0; i < num_islands; ++i) {
    model.CalcSearchDirectionData(data, w, i, &search_data[i]);
  }

  // Small enough steps along the line, so that every constraint stays in the
  // same regime, and large ones that change it.
  for (const double alpha_value : {1.0e-7, 0.35, 2.0}) {
    SCOPED_TRACE(fmt::format("alpha = {}", alpha_value));
    const AutoDiffXd alpha = {alpha_value, VectorXd::Ones(1)};
    AutoDiffXd cost = 0, dcost = 0, d2cost = 0;
    for (int i = 0; i < num_islands; ++i) {
      AutoDiffXd island_dcost, island_d2cost;
      cost += model.CalcCostAlongLine(alpha, data, i, search_data[i],
                                      &island_dcost, &island_d2cost);
      dcost += island_dcost;
      d2cost += island_d2cost;
    }
    const double scale = std::abs(dcost.value()) + std::abs(d2cost.value());
    EXPECT_NEAR(dcost.value(), cost.derivatives()[0], 10 * scale * kEpsilon);
    EXPECT_NEAR(d2cost.value(), dcost.derivatives()[0], 10 * scale * kEpsilon);
  }
}

/* Verifies that the impulse bound and the regularization follow the time step
of the model after IcfModel::UpdateTimeStep(). */
TEST_P(JointFrictionConstraintsPoolTestD, UpdateTimeStep) {
  IcfModel<double>& model = model_;
  const std::vector<double> frictions = AddJointFrictionConstraints(&model);
  model.SetSparsityPattern();
  IcfData<double> data;
  model.ResizeData(&data);
  const VectorXd v = MakeVelocities();

  const double dt = 0.5 * model.time_step();
  model.UpdateTimeStep(dt);
  model.CalcAllData(v, &data);
  const JointFrictionConstraintsDataPool<double>& friction_data =
      data.joint_friction_constraints_data();
  for (int k = 0; k < 5; ++k) {
    SCOPED_TRACE(fmt::format("constraint {}", k));
    const FrictionSpec& spec = friction_specs()[k];
    const int i = model.clique_starts()[spec.clique] + spec.dof;
    const double vk = v(i);
    // The regularization uses A = M + δt⋅D with the new time step.
    const double R = kSigma / (model.M0()(i, i) + dt * model.D0()(i));
    const double gamma_max = dt * frictions[k];
    const double y = -vk / R;
    const double gamma_expected = std::clamp(y, -gamma_max, gamma_max);
    EXPECT_NEAR(friction_data.gamma(k), gamma_expected,
                4 * kEpsilon * std::abs(gamma_expected));
    EXPECT_EQ(friction_data.G(k), std::abs(y) <= gamma_max ? 1.0 / R : 0.0);
    // The impulse bound halves, while R grows by less than a factor of two. So
    // the DoF with a friction ratio of 1.5 slides now, while the DoFs with a
    // ratio of 3 still stick.
    EXPECT_EQ(friction_data.G(k) > 0.0, spec.friction_ratio > 2.0);
  }
}

/* Verifies that reducing the joint friction constraints pool removes the
constraints on locked DoFs and keeps the others with the same data. */
TEST_P(JointFrictionConstraintsPoolTestD, Reduce) {
  IcfModel<double>& model = model_;
  UndoFloatingBodyAnnotation(&model);
  AddJointFrictionConstraints(&model);
  model.SetSparsityPattern();

  IcfData<double> data;
  model.ResizeData(&data);
  const int nv = model.num_velocities();
  const VectorXd v = MakeVelocities();
  model.CalcAllData(v, &data);
  const auto& full_pool = model.joint_friction_constraints_pool();
  const auto& full_data_pool = data.joint_friction_constraints_data();

  auto check_reduced = [&](const std::vector<int>& locked_dofs) {
    SCOPED_TRACE(fmt::format("locked_dofs [{}]", fmt::join(locked_dofs, ", ")));
    IcfModel<double> reduced_model;
    ReducedMapping mapping;
    MakeModelReducible(&model, locked_dofs);
    model.ReduceInto(&reduced_model, &mapping);
    const auto& reduced_pool = reduced_model.joint_friction_constraints_pool();

    // The full constraint index of each reduced constraint.
    std::vector<int> kept;
    for (int k = 0; k < full_pool.num_constraints(); ++k) {
      const int i =
          model.clique_starts()[full_pool.clique()[k]] + full_pool.dof()[k];
      if (mapping.velocity_subsequence.participates(i)) kept.push_back(k);
    }
    ASSERT_EQ(reduced_pool.num_constraints(), ssize(kept));

    IcfData<double> reduced_data;
    reduced_model.SetSparsityPattern();
    reduced_model.ResizeData(&reduced_data);
    const VectorXd reduced_v =
        SelectRows(v, mapping.velocity_subsequence.inverse_permutation());
    reduced_model.CalcAllData(reduced_v, &reduced_data);
    const auto& reduced_data_pool =
        reduced_data.joint_friction_constraints_data();

    for (int r = 0; r < ssize(kept); ++r) {
      const int k = kept[r];
      const int c = full_pool.clique()[k];
      EXPECT_EQ(reduced_pool.clique()[r],
                mapping.clique_subsequence.permuted_index(c));
      EXPECT_EQ(reduced_pool.dof()[r],
                mapping.clique_dof_subsequences[c].permuted_index(
                    full_pool.dof()[k]));
      EXPECT_EQ(reduced_pool.friction()[r], full_pool.friction()[k]);
      // The constraint only depends on its own DoF, so its data does not
      // change.
      EXPECT_EQ(reduced_data_pool.gamma(r), full_data_pool.gamma(k));
      EXPECT_EQ(reduced_data_pool.G(r), full_data_pool.G(k));
      EXPECT_EQ(reduced_data_pool.cost(r), full_data_pool.cost(k));
    }
  };

  // Reduce by none; essentially, just copy.
  check_reduced({});

  // Lock some DoFs without friction.
  check_reduced({0, 17});

  // Lock two of the three DoFs with friction in clique 1.
  check_reduced({8, 10});

  // Lock other DoFs in a clique with friction.
  check_reduced({7, 9, 11});

  // Lock an entire clique.
  check_reduced({6, 7, 8, 9, 10, 11});

  // Lock everything.
  std::vector<int> all_locked(nv);
  std::iota(all_locked.begin(), all_locked.end(), 0);
  check_reduced(all_locked);
}

INSTANTIATE_TEST_SUITE_P(UseIslands, JointFrictionConstraintsPoolTestD,
                         ::testing::Bool());
INSTANTIATE_TEST_SUITE_P(UseIslands, JointFrictionConstraintsPoolTestAd,
                         ::testing::Bool());

}  // namespace
}  // namespace internal
}  // namespace icf
}  // namespace contact_solvers
}  // namespace multibody
}  // namespace drake
