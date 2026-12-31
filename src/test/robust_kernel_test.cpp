#include <gtest/gtest.h>

#include <small_gicp/util/downsampling.hpp>
#include <small_gicp/util/normal_estimation.hpp>
#include <small_gicp/points/point_cloud.hpp>
#include <small_gicp/ann/kdtree.hpp>
#include <small_gicp/factors/gicp_factor.hpp>
#include <small_gicp/factors/robust_kernel.hpp>
#include <small_gicp/registration/reduction.hpp>
#include <small_gicp/registration/registration.hpp>
#include <small_gicp/benchmark/read_points.hpp>

using namespace small_gicp;

template <typename Kernel>
class RobustKernelTest : public testing::Test {};

using Kernels = testing::Types<Huber, Cauchy>;
TYPED_TEST_SUITE(RobustKernelTest, Kernels);

// The weight must be the derivative of the cost with respect to the squared error
TYPED_TEST(RobustKernelTest, WeightIsDerivativeOfCost) {
  for (const double c : {0.5, 1.0, 2.0}) {
    typename TypeParam::Setting setting;
    setting.c = c;
    const TypeParam kernel(setting);

    EXPECT_DOUBLE_EQ(kernel.cost(0.0), 0.0);
    for (double e2 = 0.1; e2 < 20.0; e2 += 0.23) {
      const double h = 1e-5;
      const double numerical = (kernel.cost(std::sqrt(e2 + h)) - kernel.cost(std::sqrt(e2 - h))) / (2.0 * h);
      EXPECT_NEAR(kernel.weight(std::sqrt(e2)), numerical, 1e-5) << "c=" << c << " e2=" << e2;
    }
  }
}

// The default optimizer (LM) must not reject the steps computed with the weights
TYPED_TEST(RobustKernelTest, Convergence) {
  const auto load = [](const std::string& path) {
    auto points = voxelgrid_sampling(PointCloud(read_ply(path)), 0.3);
    estimate_covariances(*points);
    return points;
  };
  const auto target = load("data/target.ply");
  const auto source = load("data/source.ply");
  const KdTree<PointCloud> target_tree(target);

  const Registration<RobustFactor<TypeParam, GICPFactor>, SerialReduction> registration;
  for (int axis = 0; axis < 3; axis++) {
    for (const double offset : {-0.5, 0.5}) {
      Eigen::Isometry3d init_T = Eigen::Isometry3d::Identity();
      init_T.translation()[axis] = offset;
      EXPECT_TRUE(registration.align(*target, *source, target_tree, init_T).converged) << "axis=" << axis << " offset=" << offset;
    }
  }
}
