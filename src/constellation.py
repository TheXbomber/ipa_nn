import numpy as np

# Physical constants
EARTH_RADIUS = 6371000.0  # meters (mean radius)
MU_EARTH = 3.986004418e14  # m^3/s^2 (Standard gravitational parameter)
ROTATION_SPEED_EARTH = 7.292115e-5  # rad/s (Earth's rotation speed around Z-axis)

class Satellite:
    """
    Represents a single satellite in circular orbit.
    """
    def __init__(self, sat_id: str, plane_idx: int, sat_idx: int, a: float, i: float, raan_0: float, mean_anomaly_0: float):
        """
        Args:
            sat_id: Unique string identifier for the satellite.
            plane_idx: Index of the orbital plane this satellite belongs to.
            sat_idx: Index of the satellite within its plane.
            a: Semi-major axis (meters).
            i: Inclination (radians).
            raan_0: Right Ascension of Ascending Node at t=0 (radians).
            mean_anomaly_0: Mean anomaly at t=0 (radians).
        """
        self.sat_id = sat_id
        self.plane_idx = plane_idx
        self.sat_idx = sat_idx
        self.a = a
        self.i = i
        self.raan_0 = raan_0
        self.mean_anomaly_0 = mean_anomaly_0
        
        # Calculate mean motion: n = sqrt(mu / a^3)
        self.n = np.sqrt(MU_EARTH / (self.a ** 3))
        # Orbit period: T = 2 * pi / n
        self.period = 2 * np.pi / self.n

    def get_position_eci(self, t: float) -> np.ndarray:
        """
        Calculates the satellite's position in the Earth-Centered Inertial (ECI) frame at time t.
        
        Args:
            t: Time in seconds since t=0.
            
        Returns:
            A numpy array representing [x, y, z] coordinates in meters.
        """
        # Mean anomaly at time t
        M = (self.mean_anomaly_0 + self.n * t) % (2 * np.pi)
        
        # For circular orbits, argument of latitude u is equal to mean anomaly M
        u = M
        
        # Coordinates in orbital plane
        x_orb = self.a * np.cos(u)
        y_orb = self.a * np.sin(u)
        
        # Rotate from orbital plane to ECI frame:
        cos_raan = np.cos(self.raan_0)
        sin_raan = np.sin(self.raan_0)
        cos_inc = np.cos(self.i)
        sin_inc = np.sin(self.i)
        # R_z(raan) * R_x(inc) * [x_orb, y_orb, 0]^T
        x_eci = x_orb * cos_raan - y_orb * sin_raan * cos_inc
        y_eci = x_orb * sin_raan + y_orb * cos_raan * cos_inc
        z_eci = y_orb * sin_inc
        
        return np.array([x_eci, y_eci, z_eci])

    def get_position_ecef(self, t: float) -> np.ndarray:
        """
        Calculates the satellite's position in the Earth-Centered Earth-Fixed (ECEF) frame at time t.
        
        Args:
            t: Time in seconds since t=0.
            
        Returns:
            A numpy array of shape (3,) representing [x, y, z] coordinates in meters.
        """
        pos_eci = self.get_position_eci(t)
        
        # Earth rotation angle
        theta_e = ROTATION_SPEED_EARTH * t
        
        # Rotate ECI around Z-axis by -theta_e (clockwise)
        cos_theta = np.cos(theta_e)
        sin_theta = np.sin(theta_e)
        x_ecef = pos_eci[0] * cos_theta + pos_eci[1] * sin_theta
        y_ecef = -pos_eci[0] * sin_theta + pos_eci[1] * cos_theta
        z_ecef = pos_eci[2]
        
        return np.array([x_ecef, y_ecef, z_ecef])


class WalkerDeltaConstellation:
    """
    Represents a Walker Delta satellite constellation.
    Defined by:
        T: Total number of satellites
        P: Number of orbital planes
        F: Phasing parameter (integer 0 to P-1) - relative spaxing between satellites in adjacent planes
        i: Inclination (degrees)
        h_km: Altitude above Earth's surface (km)
    """
    def __init__(self, T: int, P: int, F: int, i_deg: float, h_km: float):
        if T % P != 0:
            raise ValueError(f"Total satellites T ({T}) must be divisible by number of planes P ({P})")
        if not (0 <= F < P):
            raise ValueError(f"Phasing parameter F ({F}) must satisfy 0 <= F < P ({P})")
            
        self.T = T
        self.P = P
        self.F = F
        self.i_deg = i_deg
        self.i = np.radians(i_deg)
        self.h_km = h_km
        self.a = EARTH_RADIUS + h_km * 1000.0  # convert km to meters
        
        self.sats_per_plane = T // P
        self.satellites = []
        
        self._generate_satellites()

    def _generate_satellites(self):
        """
        Generates the satellites in the Walker Delta constellation.
        """
        for p in range(self.P):
            # RAAN (Right Ascension of the Ascending Node) of plane p: spaced equally over [0, 2*pi)
            raan = (2 * np.pi / self.P) * p
            
            for s in range(self.sats_per_plane):
                # Mean anomaly of satellite s in plane p at t=0
                # M = (2*pi/S)*s + (2*pi/T)*F*p
                mean_anomaly = (2 * np.pi / self.sats_per_plane) * s + (2 * np.pi / self.T) * self.F * p
                mean_anomaly = mean_anomaly % (2 * np.pi)
                
                sat_id = f"sat_{p}_{s}"
                sat = Satellite(
                    sat_id=sat_id,
                    plane_idx=p,
                    sat_idx=s,
                    a=self.a,
                    i=self.i,
                    raan_0=raan,
                    mean_anomaly_0=mean_anomaly
                )
                self.satellites.append(sat)

    def get_satellite_positions_eci(self, t: float) -> dict[str, np.ndarray]:
        """
        Returns a dictionary mapping satellite IDs to their ECI position vector.
        """
        return {sat.sat_id: sat.get_position_eci(t) for sat in self.satellites}

    def get_satellite_positions_ecef(self, t: float) -> dict[str, np.ndarray]:
        """
        Returns a dictionary mapping satellite IDs to their ECEF position vector.
        """
        return {sat.sat_id: sat.get_position_ecef(t) for sat in self.satellites}
