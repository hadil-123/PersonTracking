# -*- coding: utf-8 -*-
"""
Kalman Filter implementations for 3D tracking:
- KF3D: Standard Kalman Filter (linear, constant velocity model)
- EKF3D: Extended Kalman Filter (non-linear motion model with acceleration)
- UKF3D: Unscented Kalman Filter (non-linear motion model with acceleration)

Filter interface:
- predict(): Predict next state
- update(z): Update with measurement
- pos, vel, uncertainty: Properties
- set_dt(dt): Update time step

KF uses a linear constant velocity model.
EKF and UKF use a non-linear motion model with velocity-dependent acceleration.
"""
import numpy as np
from typing import Tuple, Optional
from config import get_logger

log = get_logger("filters")

# Shared noise parameters
Q_POS_SCALE = 1e-3  # Position process noise
Q_VEL_SCALE = 1e-2  # Velocity process noise
R_SCALE = 5e-3      # Measurement noise


class KF3D:
    """
    Standard Kalman Filter 3D Constant Velocity Model (Linear).
    
    State vector: [x, y, z, vx, vy, vz]
    - Position (x, y, z) and velocity (vx, vy, vz)
    """
    
    def __init__(self, dt: float, init_pos: Tuple[float, float, float], 
                 init_vel: Optional[Tuple[float, float, float]] = None):
        """Initialize Kalman Filter."""
        self.dt = float(dt)
        
        # State vector: [x, y, z, vx, vy, vz]
        self.x = np.zeros((6, 1), dtype=np.float64)
        self.x[0:3, 0] = np.array(init_pos, dtype=np.float64)
        if init_vel is not None:
            self.x[3:6, 0] = np.array(init_vel, dtype=np.float64)
        
        # Pedestrian speed constraints (set by tracker for pedestrian tracks)
        # Normally, the walking speed of the pedestrian is approximately 1.1–1.5 m/s.
        self.pedestrian_speed_min = None  # Will be set if this is a pedestrian track
        self.pedestrian_speed_max = None  # Will be set if this is a pedestrian track
        
        # State transition matrix (constant velocity model)
        self.A = self._build_A(self.dt)
        
        # Observation matrix (we only observe position)
        self.H = np.array([[1, 0, 0, 0, 0, 0],
                           [0, 1, 0, 0, 0, 0],
                           [0, 0, 1, 0, 0, 0]], dtype=np.float64)
        
        # Process noise covariance (Q)
        self.Q = np.diag([
            Q_POS_SCALE, Q_POS_SCALE, Q_POS_SCALE,
            Q_VEL_SCALE, Q_VEL_SCALE, Q_VEL_SCALE
        ])
        
        # Measurement noise covariance (R)
        self.R = np.eye(3, dtype=np.float64) * R_SCALE
        
        # State covariance matrix (initial uncertainty)
        self.P = np.eye(6, dtype=np.float64)
        self.P[3:6, 3:6] *= 10.0  # Higher initial uncertainty for velocity
        
        log.debug("KF init: dt=%.4f pos=%s", self.dt, self.x[0:3, 0].ravel())

    def _build_A(self, dt: float) -> np.ndarray:
        """Build state transition matrix for given dt."""
        return np.array([[1, 0, 0, dt, 0, 0],
                         [0, 1, 0, 0, dt, 0],
                         [0, 0, 1, 0, 0, dt],
                         [0, 0, 0, 1, 0, 0],
                         [0, 0, 0, 0, 1, 0],
                         [0, 0, 0, 0, 0, 1]], dtype=np.float64)

    def predict(self) -> None:
        """Predict next state and update covariance."""
        self.x = self.A @ self.x
        self.P = self.A @ self.P @ self.A.T + self.Q
        
        # Ensure P remains positive semi-definite
        self.P = (self.P + self.P.T) / 2.0
        self.P += np.eye(6, dtype=np.float64) * 1e-8
        
        # Constrain pedestrian velocity after prediction
        self._constrain_pedestrian_velocity()
        
        log.debug("KF predict -> pos=%s vel=%s", 
                 self.x[0:3, 0].ravel(), self.x[3:6, 0].ravel())

    def _constrain_pedestrian_velocity(self) -> None:
        """Constrain velocity magnitude for pedestrian tracks to typical walking speed range."""
        if self.pedestrian_speed_min is not None and self.pedestrian_speed_max is not None:
            vel = self.x[3:6, 0]
            vel_mag = np.linalg.norm(vel)
            
            if vel_mag > 1e-6:  # If velocity is non-zero
                # Clamp velocity magnitude to pedestrian speed range
                if vel_mag < self.pedestrian_speed_min:
                    # Scale up to minimum speed (maintain direction)
                    vel_normalized = vel / vel_mag
                    self.x[3:6, 0] = vel_normalized * self.pedestrian_speed_min
                elif vel_mag > self.pedestrian_speed_max:
                    # Scale down to maximum speed (maintain direction)
                    vel_normalized = vel / vel_mag
                    self.x[3:6, 0] = vel_normalized * self.pedestrian_speed_max
    
    def update(self, z: Tuple[float, float, float]) -> None:
        """Update state with measurement."""
        z = np.asarray(z, dtype=np.float64).reshape(3, 1)
        
        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R
        S = (S + S.T) / 2.0
        S += np.eye(3, dtype=np.float64) * 1e-8
        
        # Kalman gain
        try:
            K = self.P @ self.H.T @ np.linalg.solve(S, np.eye(3))
        except np.linalg.LinAlgError:
            K = self.P @ self.H.T @ np.linalg.pinv(S)
            log.warning("KF update: S singular, using pseudo-inverse")
        
        # Innovation and update
        innov = z - self.H @ self.x
        self.x = self.x + K @ innov
        I_KH = np.eye(6) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        self.P = (self.P + self.P.T) / 2.0
        
        # Constrain pedestrian velocity after update
        self._constrain_pedestrian_velocity()
        
        log.debug("KF update: z=%s -> pos=%s", z.ravel(), self.x[0:3, 0].ravel())

    @property
    def pos(self) -> np.ndarray:
        """Get current position estimate."""
        # Ensure we return a 1D array of shape (3,)
        pos = self.x[0:3, 0].copy()
        # Reshape to ensure it's 1D (in case it's 2D)
        if pos.ndim > 1:
            pos = pos.flatten()
        return pos

    @property
    def vel(self) -> np.ndarray:
        """Get current velocity estimate."""
        return self.x[3:6, 0].copy()

    @property
    def uncertainty(self) -> float:
        """Get position uncertainty (trace of position covariance)."""
        return float(np.trace(self.P[0:3, 0:3]))
    
    def get_innovation_covariance(self) -> np.ndarray:
        """
        Get innovation covariance S = H @ P @ H.T + R.
        
        This is the covariance of the measurement residual (innovation).
        Used internally by the Kalman filter for state updates.
        
        Returns:
            3x3 innovation covariance matrix S
        """
        S = self.H @ self.P @ self.H.T + self.R
        S = (S + S.T) / 2.0  # Ensure symmetry
        S += np.eye(3, dtype=np.float64) * 1e-8  # Ensure positive definite
        return S

    def set_dt(self, dt: float) -> None:
        """Update time step and rebuild transition matrix."""
        d = float(dt)
        if not np.isfinite(d) or d <= 0:
            log.warning("dt invalide (%.6f), inchangé (%.6f)", d, self.dt)
            return
        self.dt = d
        self.A = self._build_A(self.dt)
        log.debug("KF set_dt: dt=%.6f", self.dt)


class EKF3D:
    """
    Extended Kalman Filter 3D with Non-Linear Motion Model.
    
    Uses a non-linear motion model with velocity-dependent acceleration.
    The transition function f(x) is non-linear, requiring Jacobian computation.
    
    State vector: [x, y, z, vx, vy, vz]
    - Position (x, y, z) and velocity (vx, vy, vz)
    
    Motion model: Includes acceleration that depends on velocity magnitude
    (models friction/adaptive acceleration for pedestrian motion).
    """
    
    def __init__(self, dt: float, init_pos: Tuple[float, float, float], 
                 init_vel: Optional[Tuple[float, float, float]] = None):
        """Initialize Extended Kalman Filter."""
        self.dt = float(dt)
        
        # State vector: [x, y, z, vx, vy, vz]
        self.x = np.zeros((6, 1), dtype=np.float64)
        self.x[0:3, 0] = np.array(init_pos, dtype=np.float64)
        if init_vel is not None:
            self.x[3:6, 0] = np.array(init_vel, dtype=np.float64)
        
        # Pedestrian speed constraints (set by tracker for pedestrian tracks)
        # Normally, the walking speed of the pedestrian is approximately 1.1–1.5 m/s.
        self.pedestrian_speed_min = None  # Will be set if this is a pedestrian track
        self.pedestrian_speed_max = None  # Will be set if this is a pedestrian track
        
        # Non-linear motion parameters
        self.acceleration_factor = 0.5  # Acceleration scaling factor
        self.friction_factor = 0.1      # Friction/velocity decay factor
        
        # Observation matrix (we only observe position)
        self.H = np.array([[1, 0, 0, 0, 0, 0],
                           [0, 1, 0, 0, 0, 0],
                           [0, 0, 1, 0, 0, 0]], dtype=np.float64)
        
        # Process noise covariance (Q) - use shared constants
        self.Q = np.diag([
            Q_POS_SCALE, Q_POS_SCALE, Q_POS_SCALE,
            Q_VEL_SCALE, Q_VEL_SCALE, Q_VEL_SCALE
        ])
        
        # Measurement noise covariance (R)
        self.R = np.eye(3, dtype=np.float64) * R_SCALE
        
        # State covariance matrix (initial uncertainty)
        self.P = np.eye(6, dtype=np.float64)
        self.P[3:6, 3:6] *= 10.0  # Higher initial uncertainty for velocity
        
        log.debug("EKF init: dt=%.4f pos=%s", self.dt, self.x[0:3, 0].ravel())
    
    def _transition_nonlinear(self, x: np.ndarray) -> np.ndarray:
        """
        Non-linear transition function: f(x).
        
        Models motion with velocity-dependent acceleration:
        - Position update: p_new = p + v*dt + 0.5*a*dt^2
        - Velocity update: v_new = v + a*dt - friction*v
        
        Where acceleration a depends on velocity direction and magnitude.
        """
        dt = self.dt
        pos = x[0:3, 0]
        vel = x[3:6, 0]
        
        # Compute velocity magnitude
        vel_mag = np.linalg.norm(vel)
        
        # Non-linear acceleration: depends on velocity direction
        # Acceleration tends to maintain current direction with adaptive magnitude
        if vel_mag > 1e-6:
            vel_unit = vel / vel_mag
            # Acceleration magnitude depends on current speed (adaptive)
            accel_mag = self.acceleration_factor * (1.0 - np.exp(-vel_mag))
            accel = accel_mag * vel_unit
        else:
            accel = np.zeros(3)
        
        # Apply friction (velocity decay)
        vel_decay = 1.0 - self.friction_factor * dt
        
        # Predict new state
        x_new = np.zeros((6, 1), dtype=np.float64)
        x_new[0:3, 0] = pos + vel * dt + 0.5 * accel * dt * dt
        x_new[3:6, 0] = vel * vel_decay + accel * dt
        
        return x_new
    
    def _jacobian_F(self) -> np.ndarray:
        """
        Compute Jacobian of transition function f(x) at current state.
        
        F = ∂f/∂x evaluated at current state x.
        """
        dt = self.dt
        vel = self.x[3:6, 0]
        vel_mag = np.linalg.norm(vel)
        
        # Initialize Jacobian
        F = np.zeros((6, 6), dtype=np.float64)
        
        # Position derivatives: ∂p_new/∂p = I, ∂p_new/∂v = I*dt + 0.5*dt^2*∂a/∂v
        F[0:3, 0:3] = np.eye(3)  # ∂p_new/∂p
        
        if vel_mag > 1e-6:
            vel_unit = vel / vel_mag
            
            # ∂a/∂v computation (acceleration derivative w.r.t. velocity)
            # a = accel_factor * (1 - exp(-|v|)) * v/|v|
            # Using chain rule and product rule
            exp_term = np.exp(-vel_mag)
            accel_mag = self.acceleration_factor * (1.0 - exp_term)
            
            # ∂(v/|v|)/∂v = (I - v*v^T/|v|^2) / |v|
            vel_unit_outer = np.outer(vel_unit, vel_unit)
            d_vel_unit_dv = (np.eye(3) - vel_unit_outer) / vel_mag
            
            # ∂(accel_mag)/∂v = accel_factor * exp(-|v|) * v/|v|
            d_accel_mag_dv = self.acceleration_factor * exp_term * vel_unit
            
            # ∂a/∂v = accel_mag * ∂(v/|v|)/∂v + (v/|v|) * ∂(accel_mag)/∂v
            d_accel_dv = accel_mag * d_vel_unit_dv + np.outer(vel_unit, d_accel_mag_dv)
            
            F[0:3, 3:6] = np.eye(3) * dt + 0.5 * dt * dt * d_accel_dv
        else:
            F[0:3, 3:6] = np.eye(3) * dt
        
        # Velocity derivatives: ∂v_new/∂v = decay*I + dt*∂a/∂v, ∂v_new/∂p = 0
        vel_decay = 1.0 - self.friction_factor * dt
        F[3:6, 3:6] = np.eye(3) * vel_decay
        
        if vel_mag > 1e-6:
            vel_unit = vel / vel_mag
            exp_term = np.exp(-vel_mag)
            accel_mag = self.acceleration_factor * (1.0 - exp_term)
            vel_unit_outer = np.outer(vel_unit, vel_unit)
            d_vel_unit_dv = (np.eye(3) - vel_unit_outer) / vel_mag
            d_accel_mag_dv = self.acceleration_factor * exp_term * vel_unit
            d_accel_dv = accel_mag * d_vel_unit_dv + np.outer(vel_unit, d_accel_mag_dv)
            F[3:6, 3:6] += dt * d_accel_dv
        
        return F
    
    def _jacobian_H(self) -> np.ndarray:
        """
        Compute Jacobian of observation function h(x).
        For position observation, this is linear: h(x) = H * x
        """
        return self.H

    def _constrain_pedestrian_velocity(self) -> None:
        """Constrain velocity magnitude for pedestrian tracks to typical walking speed range."""
        if self.pedestrian_speed_min is not None and self.pedestrian_speed_max is not None:
            vel = self.x[3:6, 0]
            vel_mag = np.linalg.norm(vel)
            
            if vel_mag > 1e-6:  # If velocity is non-zero
                # Clamp velocity magnitude to pedestrian speed range
                if vel_mag < self.pedestrian_speed_min:
                    # Scale up to minimum speed (maintain direction)
                    vel_normalized = vel / vel_mag
                    self.x[3:6, 0] = vel_normalized * self.pedestrian_speed_min
                elif vel_mag > self.pedestrian_speed_max:
                    # Scale down to maximum speed (maintain direction)
                    vel_normalized = vel / vel_mag
                    self.x[3:6, 0] = vel_normalized * self.pedestrian_speed_max
    
    def predict(self) -> None:
        """Predict next state and update covariance using non-linear model."""
        # State prediction: x = f(x) (non-linear)
        self.x = self._transition_nonlinear(self.x)
        
        # Covariance prediction: P = F * P * F^T + Q
        # F is the Jacobian evaluated at current state
        F_jacobian = self._jacobian_F()
        self.P = F_jacobian @ self.P @ F_jacobian.T + self.Q
        
        # Ensure P remains positive semi-definite
        self.P = (self.P + self.P.T) / 2.0
        self.P += np.eye(6, dtype=np.float64) * 1e-8
        
        # Constrain pedestrian velocity after prediction
        self._constrain_pedestrian_velocity()
        
        log.debug("EKF predict -> pos=%s vel=%s", 
                 self.x[0:3, 0].ravel(), self.x[3:6, 0].ravel())

    def update(self, z: Tuple[float, float, float]) -> None:
        """Update state with measurement."""
        z = np.asarray(z, dtype=np.float64).reshape(3, 1)
        
        # Predicted observation: h(x)
        # For position observation: h(x) = H * x (linear)
        z_pred = self.H @ self.x
        
        # Innovation covariance: S = H * P * H^T + R
        H_jacobian = self._jacobian_H()
        S = H_jacobian @ self.P @ H_jacobian.T + self.R
        S = (S + S.T) / 2.0
        S += np.eye(3, dtype=np.float64) * 1e-8
        
        # Kalman gain: K = P * H^T * S^(-1)
        try:
            K = self.P @ H_jacobian.T @ np.linalg.solve(S, np.eye(3))
        except np.linalg.LinAlgError:
            K = self.P @ H_jacobian.T @ np.linalg.pinv(S)
            log.warning("EKF update: S singular, using pseudo-inverse")
        
        # Innovation: y = z - h(x)
        innov = z - z_pred
        
        # State update: x = x + K * y
        self.x = self.x + K @ innov
        
        # Covariance update: P = (I - K * H) * P * (I - K * H)^T + K * R * K^T
        I_KH = np.eye(6) - K @ H_jacobian
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        self.P = (self.P + self.P.T) / 2.0
        
        # Constrain pedestrian velocity after update
        self._constrain_pedestrian_velocity()
        
        log.debug("EKF update: z=%s -> pos=%s", z.ravel(), self.x[0:3, 0].ravel())

    @property
    def pos(self) -> np.ndarray:
        """Get current position estimate."""
        pos = self.x[0:3, 0].copy()
        if pos.ndim > 1:
            pos = pos.flatten()
        return pos

    @property
    def vel(self) -> np.ndarray:
        """Get current velocity estimate."""
        return self.x[3:6, 0].copy()

    @property
    def uncertainty(self) -> float:
        """Get position uncertainty (trace of position covariance)."""
        return float(np.trace(self.P[0:3, 0:3]))
    
    def get_innovation_covariance(self) -> np.ndarray:
        """
        Get innovation covariance S = H_jacobian @ P @ H_jacobian.T + R.
        
        This is the covariance of the measurement residual (innovation).
        Used internally by the Extended Kalman filter for state updates.
        
        Returns:
            3x3 innovation covariance matrix S
        """
        H_jacobian = self._jacobian_H()
        S = H_jacobian @ self.P @ H_jacobian.T + self.R
        S = (S + S.T) / 2.0  # Ensure symmetry
        S += np.eye(3, dtype=np.float64) * 1e-8  # Ensure positive definite
        return S

    def set_dt(self, dt: float) -> None:
        """Update time step."""
        d = float(dt)
        if not np.isfinite(d) or d <= 0:
            log.warning("dt invalide (%.6f), inchangé (%.6f)", d, self.dt)
            return
        self.dt = d
        log.debug("EKF set_dt: dt=%.6f", self.dt)


class UKF3D:
    """
    Unscented Kalman Filter 3D with Non-Linear Motion Model.
    
    Uses sigma points and unscented transform to handle non-linear motion model.
    The transition function f(x) is non-linear, requiring sigma point propagation.
    
    State vector: [x, y, z, vx, vy, vz]
    - Position (x, y, z) and velocity (vx, vy, vz)
    
    Motion model: Includes acceleration that depends on velocity magnitude
    (models friction/adaptive acceleration for pedestrian motion).
    """
    
    def __init__(self, dt: float, init_pos: Tuple[float, float, float], 
                 init_vel: Optional[Tuple[float, float, float]] = None,
                 alpha: float = 1e-3,
                 beta: float = 2.0,
                 kappa: float = 0.0):
        """
        Initialize Unscented Kalman Filter.
        
        Args:
            dt: Time step
            init_pos: Initial position (x, y, z)
            init_vel: Initial velocity (vx, vy, vz), optional
            alpha: UKF spread parameter (typically 1e-3)
            beta: UKF prior knowledge parameter (typically 2.0)
            kappa: UKF secondary scaling parameter (typically 0.0)
        """
        self.dt = float(dt)
        self.n = 6  # State dimension
        
        # State vector: [x, y, z, vx, vy, vz]
        self.x = np.zeros((self.n, 1), dtype=np.float64)
        self.x[0:3, 0] = np.array(init_pos, dtype=np.float64)
        if init_vel is not None:
            self.x[3:6, 0] = np.array(init_vel, dtype=np.float64)
        
        # Pedestrian speed constraints (set by tracker for pedestrian tracks)
        # Normally, the walking speed of the pedestrian is approximately 1.1–1.5 m/s.
        self.pedestrian_speed_min = None  # Will be set if this is a pedestrian track
        self.pedestrian_speed_max = None  # Will be set if this is a pedestrian track
        
        # Non-linear motion parameters (same as EKF)
        self.acceleration_factor = 0.5  # Acceleration scaling factor
        self.friction_factor = 0.1      # Friction/velocity decay factor
        
        # Observation matrix (we only observe position)
        self.H = np.array([[1, 0, 0, 0, 0, 0],
                           [0, 1, 0, 0, 0, 0],
                           [0, 0, 1, 0, 0, 0]], dtype=np.float64)
        
        # Process noise covariance (Q)
        self.Q = np.diag([
            Q_POS_SCALE, Q_POS_SCALE, Q_POS_SCALE,
            Q_VEL_SCALE, Q_VEL_SCALE, Q_VEL_SCALE
        ])
        
        # Measurement noise covariance (R)
        self.R = np.eye(3, dtype=np.float64) * R_SCALE
        
        # State covariance matrix (initial uncertainty)
        self.P = np.eye(self.n, dtype=np.float64)
        self.P[3:6, 3:6] *= 10.0  # Higher initial uncertainty for velocity
        
        # UKF parameters
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.kappa = float(kappa)
        
        # Compute lambda and gamma
        self.lambda_ = self.alpha ** 2 * (self.n + self.kappa) - self.n
        self.gamma = np.sqrt(self.n + self.lambda_)
        
        # Weights for mean
        self.Wm0 = self.lambda_ / (self.n + self.lambda_)
        self.Wmi = 1.0 / (2.0 * (self.n + self.lambda_))
        
        # Weights for covariance
        self.Wc0 = self.lambda_ / (self.n + self.lambda_) + (1 - self.alpha ** 2 + self.beta)
        self.Wci = 1.0 / (2.0 * (self.n + self.lambda_))
        
        log.debug("UKF init: dt=%.4f pos=%s alpha=%.4f beta=%.2f kappa=%.2f", 
                 self.dt, self.x[0:3, 0].ravel(), self.alpha, self.beta, self.kappa)
    
    def _compute_sigma_points(self) -> np.ndarray:
        """
        Compute sigma points from current state and covariance using unscented transform.
        
        Returns:
            Sigma points matrix of shape (n, 2n+1)
        """
        # Square root of covariance
        try:
            sqrt_P = np.linalg.cholesky(self.P)
        except np.linalg.LinAlgError:
            # If not positive definite, use SVD
            U, s, Vt = np.linalg.svd(self.P)
            sqrt_P = U @ np.diag(np.sqrt(np.maximum(s, 1e-8))) @ Vt
        
        # Create sigma points: 2n+1 points
        sigma_points = np.zeros((self.n, 2 * self.n + 1))
        
        # First point is the mean
        sigma_points[:, 0] = self.x[:, 0]
        
        # Remaining 2n points: x ± gamma * sqrt(P)
        for i in range(self.n):
            sigma_points[:, i + 1] = self.x[:, 0] + self.gamma * sqrt_P[:, i]
            sigma_points[:, i + self.n + 1] = self.x[:, 0] - self.gamma * sqrt_P[:, i]
        
        return sigma_points
    
    def _constrain_pedestrian_velocity(self) -> None:
        """Constrain velocity magnitude for pedestrian tracks to typical walking speed range."""
        if self.pedestrian_speed_min is not None and self.pedestrian_speed_max is not None:
            vel = self.x[3:6, 0]
            vel_mag = np.linalg.norm(vel)
            
            if vel_mag > 1e-6:  # If velocity is non-zero
                # Clamp velocity magnitude to pedestrian speed range
                if vel_mag < self.pedestrian_speed_min:
                    # Scale up to minimum speed (maintain direction)
                    vel_normalized = vel / vel_mag
                    self.x[3:6, 0] = vel_normalized * self.pedestrian_speed_min
                elif vel_mag > self.pedestrian_speed_max:
                    # Scale down to maximum speed (maintain direction)
                    vel_normalized = vel / vel_mag
                    self.x[3:6, 0] = vel_normalized * self.pedestrian_speed_max
    
    def _transition_nonlinear(self, x: np.ndarray) -> np.ndarray:
        """
        Non-linear transition function: f(x).
        
        Same as EKF: models motion with velocity-dependent acceleration.
        This is where the non-linearity is handled via unscented transform.
        """
        dt = self.dt
        pos = x[0:3, 0] if x.ndim > 1 else x[0:3]
        vel = x[3:6, 0] if x.ndim > 1 else x[3:6]
        
        # Ensure arrays are 1D
        if pos.ndim > 1:
            pos = pos.flatten()
        if vel.ndim > 1:
            vel = vel.flatten()
        
        # Compute velocity magnitude
        vel_mag = np.linalg.norm(vel)
        
        # Non-linear acceleration: depends on velocity direction
        if vel_mag > 1e-6:
            vel_unit = vel / vel_mag
            # Acceleration magnitude depends on current speed (adaptive)
            accel_mag = self.acceleration_factor * (1.0 - np.exp(-vel_mag))
            accel = accel_mag * vel_unit
        else:
            accel = np.zeros(3)
        
        # Apply friction (velocity decay)
        vel_decay = 1.0 - self.friction_factor * dt
        
        # Predict new state
        x_new = np.zeros((6, 1), dtype=np.float64)
        x_new[0:3, 0] = pos + vel * dt + 0.5 * accel * dt * dt
        x_new[3:6, 0] = vel * vel_decay + accel * dt
        
        return x_new

    def predict(self) -> None:
        """
        Predict next state and update covariance using unscented transform.
        
        Uses sigma points to propagate through non-linear transition function.
        """
        # Compute sigma points
        sigma_points = self._compute_sigma_points()
        
        # Propagate sigma points through NON-LINEAR transition function
        # This is the key difference: using unscented transform for non-linear f(x)
        sigma_points_pred = np.zeros_like(sigma_points)
        for i in range(2 * self.n + 1):
            x_sigma = sigma_points[:, i:i+1]
            sigma_points_pred[:, i:i+1] = self._transition_nonlinear(x_sigma)
        
        # Compute predicted mean using weighted sum of transformed sigma points
        self.x = np.zeros((self.n, 1))
        self.x[:, 0] = self.Wm0 * sigma_points_pred[:, 0]
        for i in range(1, 2 * self.n + 1):
            self.x[:, 0] += self.Wmi * sigma_points_pred[:, i]
        
        # Compute predicted covariance using weighted sum of differences
        self.P = np.zeros((self.n, self.n))
        diff = sigma_points_pred[:, 0:1] - self.x
        self.P = self.Wc0 * (diff @ diff.T)
        for i in range(1, 2 * self.n + 1):
            diff = sigma_points_pred[:, i:i+1] - self.x
            self.P += self.Wci * (diff @ diff.T)
        
        # Add process noise
        self.P += self.Q
        
        # Ensure P remains positive semi-definite
        self.P = (self.P + self.P.T) / 2.0
        self.P += np.eye(self.n, dtype=np.float64) * 1e-8
        
        # Constrain pedestrian velocity after prediction
        self._constrain_pedestrian_velocity()
        
        log.debug("UKF predict -> pos=%s vel=%s", 
                 self.x[0:3, 0].ravel(), self.x[3:6, 0].ravel())
    
    def _observation(self, x: np.ndarray) -> np.ndarray:
        """
        Observation function: h(x).
        
        For position observation, this is linear: h(x) = H * x
        But we use unscented transform to propagate sigma points through h(x).
        """
        # Ensure x is column vector
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        return self.H @ x

    def update(self, z: Tuple[float, float, float]) -> None:
        """
        Update state with measurement using unscented transform.
        
        Propagates sigma points through observation function h(x).
        """
        z = np.asarray(z, dtype=np.float64).reshape(3, 1)
        
        # Compute sigma points
        sigma_points = self._compute_sigma_points()
        
        # Propagate sigma points through observation function
        # Using unscented transform for h(x) (even though it's linear)
        z_sigma = np.zeros((3, 2 * self.n + 1))
        for i in range(2 * self.n + 1):
            x_sigma = sigma_points[:, i:i+1]
            z_sigma[:, i:i+1] = self._observation(x_sigma)
        
        # Compute predicted observation mean using weighted sum
        z_pred = np.zeros((3, 1))
        z_pred[:, 0] = self.Wm0 * z_sigma[:, 0]
        for i in range(1, 2 * self.n + 1):
            z_pred[:, 0] += self.Wmi * z_sigma[:, i]
        
        # Compute innovation covariance using weighted sum
        S = np.zeros((3, 3))
        diff = z_sigma[:, 0:1] - z_pred
        S = self.Wc0 * (diff @ diff.T)
        for i in range(1, 2 * self.n + 1):
            diff = z_sigma[:, i:i+1] - z_pred
            S += self.Wci * (diff @ diff.T)
        S += self.R
        S = (S + S.T) / 2.0
        S += np.eye(3, dtype=np.float64) * 1e-8
        
        # Compute cross-covariance Pxz
        Pxz = np.zeros((self.n, 3))
        diff_x = sigma_points[:, 0:1] - self.x
        diff_z = z_sigma[:, 0:1] - z_pred
        Pxz = self.Wc0 * (diff_x @ diff_z.T)
        for i in range(1, 2 * self.n + 1):
            diff_x = sigma_points[:, i:i+1] - self.x
            diff_z = z_sigma[:, i:i+1] - z_pred
            Pxz += self.Wci * (diff_x @ diff_z.T)
        
        # Kalman gain
        try:
            K = Pxz @ np.linalg.solve(S, np.eye(3))
        except np.linalg.LinAlgError:
            K = Pxz @ np.linalg.pinv(S)
            log.warning("UKF update: S singular, using pseudo-inverse")
        
        # Innovation
        innov = z - z_pred
        
        # State update
        self.x = self.x + K @ innov
        
        # Covariance update
        self.P = self.P - K @ S @ K.T
        self.P = (self.P + self.P.T) / 2.0
        self.P += np.eye(self.n, dtype=np.float64) * 1e-8
        
        # Constrain pedestrian velocity after update
        self._constrain_pedestrian_velocity()
        
        log.debug("UKF update: z=%s -> pos=%s", z.ravel(), self.x[0:3, 0].ravel())

    @property
    def pos(self) -> np.ndarray:
        """Get current position estimate."""
        pos = self.x[0:3, 0].copy()
        if pos.ndim > 1:
            pos = pos.flatten()
        return pos

    @property
    def vel(self) -> np.ndarray:
        """Get current velocity estimate."""
        return self.x[3:6, 0].copy()

    @property
    def uncertainty(self) -> float:
        """Get position uncertainty (trace of position covariance)."""
        return float(np.trace(self.P[0:3, 0:3]))
    
    def get_innovation_covariance(self) -> np.ndarray:
        """
        Get innovation covariance S (computed using current state).
        
        This is the covariance of the measurement residual (innovation).
        Used internally by the Unscented Kalman filter for state updates.
        
        Note: For UKF, S is computed using weighted sigma points during update.
        This method computes an approximation using current P.
        
        Returns:
            3x3 innovation covariance matrix S
        """
        # Approximate innovation covariance using current P
        # For UKF, full computation requires sigma points (done in update)
        # Use full P matrix: H is 3x6, P is 6x6, so H @ P @ H.T gives 3x3
        S = self.H @ self.P @ self.H.T + self.R
        S = (S + S.T) / 2.0  # Ensure symmetry
        S += np.eye(3, dtype=np.float64) * 1e-8  # Ensure positive definite
        return S

    def set_dt(self, dt: float) -> None:
        """Update time step."""
        d = float(dt)
        if not np.isfinite(d) or d <= 0:
            log.warning("dt invalide (%.6f), inchangé (%.6f)", d, self.dt)
            return
        self.dt = d
        log.debug("UKF set_dt: dt=%.6f", self.dt)

