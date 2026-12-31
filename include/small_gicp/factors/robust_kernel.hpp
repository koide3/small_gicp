// SPDX-FileCopyrightText: Copyright 2024 Kenji Koide
// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>
#include <Eigen/Core>
#include <Eigen/Geometry>

namespace small_gicp {

/// @brief Huber robust kernel
struct Huber {
public:
  /// @brief Huber robust kernel setting
  struct Setting {
    double c = 1.0;  ///< Kernel width
  };

  /// @brief Constructor
  Huber(const Setting& setting) : c(setting.c) {}

  /// @brief Compute the weight for an error
  /// @param e Error
  /// @return  Weight
  double weight(double e) const {
    const double e_abs = std::abs(e);
    return e_abs < c ? 1.0 : c / e_abs;
  }

  /// @brief Compute the cost for an error. The weight is the derivative of the cost with respect to e^2.
  /// @param e Error
  /// @return  Cost
  double cost(double e) const {
    const double e_abs = std::abs(e);
    return e_abs < c ? e * e : c * (2.0 * e_abs - c);
  }

public:
  const double c;  ///< Kernel width
};

/// @brief Cauchy robust kernel
struct Cauchy {
public:
  /// @brief Huber robust kernel setting
  struct Setting {
    double c = 1.0;  ///< Kernel width
  };

  /// @brief Constructor
  Cauchy(const Setting& setting) : c(setting.c) {}

  /// @brief Compute the weight for an error
  /// @param e Error
  /// @return  Weight
  double weight(double e) const { return c / (c + e * e); }

  /// @brief Compute the cost for an error. The weight is the derivative of the cost with respect to e^2.
  /// @param e Error
  /// @return  Cost
  double cost(double e) const { return c * std::log1p(e * e / c); }

public:
  const double c;  ///< Kernel width
};

/// @brief Robustify a factor with a robust kernel
/// @tparam Kernel  Robust kernel
/// @tparam Factor  Factor
template <typename Kernel, typename Factor>
struct RobustFactor {
public:
  /// @brief Robust factor setting
  struct Setting {
    typename Kernel::Setting robust_kernel;  ///< Robust kernel setting
    typename Factor::Setting factor;         ///< Factor setting
  };

  /// @brief Constructor
  RobustFactor(const Setting& setting = Setting()) : robust_kernel(setting.robust_kernel), factor(setting.factor) {}

  /// @brief Linearize the factor
  template <typename TargetPointCloud, typename SourcePointCloud, typename TargetTree, typename CorrespondenceRejector>
  bool linearize(
    const TargetPointCloud& target,
    const SourcePointCloud& source,
    const TargetTree& target_tree,
    const Eigen::Isometry3d& T,
    size_t source_index,
    const CorrespondenceRejector& rejector,
    Eigen::Matrix<double, 6, 6>* H,
    Eigen::Matrix<double, 6, 1>* b,
    double* e) {
    if (!factor.linearize(target, source, target_tree, T, source_index, rejector, H, b, e)) {
      return false;
    }

    // Robustify the linearized factor
    const double e_sqrt = std::sqrt(*e);
    const double w = robust_kernel.weight(e_sqrt);
    *H *= w;
    *b *= w;
    *e = robust_kernel.cost(e_sqrt);

    return true;
  }

  /// @brief Evaluate error
  template <typename TargetPointCloud, typename SourcePointCloud>
  double error(const TargetPointCloud& target, const SourcePointCloud& source, const Eigen::Isometry3d& T) const {
    return robust_kernel.cost(std::sqrt(factor.error(target, source, T)));
  }

  /// @brief  Check if the factor is inlier
  bool inlier() const { return factor.inlier(); }

public:
  Kernel robust_kernel;  ///< Robust kernel
  Factor factor;         ///< Factor
};

}  // namespace small_gicp
