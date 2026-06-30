import numpy as np
from src.constellation import EARTH_RADIUS

class GroundStation:
    """
    Represents a ground station on Earth's surface.
    """
    def __init__(self, station_id: str, lat_deg: float, lon_deg: float, alt_m: float = 0.0):
        """
        Args:
            station_id: Unique string identifier for the ground station.
            lat_deg: Latitude in degrees (-90 to 90).
            lon_deg: Longitude in degrees (-180 to 180).
            alt_m: Altitude above sea level in meters.
        """
        self.station_id = station_id
        self.lat_deg = lat_deg
        self.lon_deg = lon_deg
        self.alt_m = alt_m
        
        self.lat = np.radians(lat_deg)
        self.lon = np.radians(lon_deg)
        
        # Calculate ECEF position assuming spherical Earth
        r = EARTH_RADIUS + alt_m
        self.ecef_pos = np.array([
            r * np.cos(self.lat) * np.cos(self.lon),
            r * np.cos(self.lat) * np.sin(self.lon),
            r * np.sin(self.lat)
        ])

    def get_position_ecef(self) -> np.ndarray:
        """
        Returns the ground station's ECEF coordinates.
        """
        return self.ecef_pos

    def elevation_angle_rad(self, sat_ecef_pos: np.ndarray) -> float:
        """
        Calculates the elevation angle of a satellite from this ground station.
        
        Args:
            sat_ecef_pos: 3D numpy array of satellite coordinates in ECEF frame.
            
        Returns:
            Elevation angle in radians.
        """
        # Vector from ground station to satellite
        d = sat_ecef_pos - self.ecef_pos
        d_norm = np.linalg.norm(d)
        
        if d_norm == 0:
            return np.pi / 2  # Directly overhead if overlapping (theoretical)
            
        # Normal vector to Earth at ground station (pointing up)
        n = self.ecef_pos / np.linalg.norm(self.ecef_pos)
        
        # Sine of elevation angle is dot product of normalized d and n
        sin_el = np.dot(d, n) / d_norm
        
        # Clip to [-1.0, 1.0] to prevent floating point issues in arcsin
        sin_el = np.clip(sin_el, -1.0, 1.0)
        
        return np.arcsin(sin_el)

    def elevation_angle_deg(self, sat_ecef_pos: np.ndarray) -> float:
        """
        Calculates the elevation angle of a satellite from this ground station in degrees.
        """
        return np.degrees(self.elevation_angle_rad(sat_ecef_pos))

    def is_visible(self, sat_ecef_pos: np.ndarray, min_elevation_deg: float) -> bool:
        """
        Checks if the satellite is visible to the ground station above a minimum elevation threshold.
        """
        return self.elevation_angle_deg(sat_ecef_pos) >= min_elevation_deg
