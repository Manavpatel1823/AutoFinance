from pathlib import Path
import json
from typing import Any, Optional, TypeVar, Generic, Callable
from datetime import datetime, timedelta
import logging
from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar('T')

class CacheConfig(BaseModel):
    """Configuration for cache behavior"""
    memory_ttl: int = 900  # 15 minutes in seconds
    disk_ttl: int = 86400  # 24 hours in seconds
    base_cache_dir: Path = Path(".cache")
    
class CacheEntry(BaseModel, Generic[T]):
    """Generic cache entry structure"""
    data: T
    timestamp: datetime

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat(),
            Path: str
        }

class CacheManager:
    """Generic cache manager supporting both memory and disk caching"""
    
    def __init__(self, namespace: str, config: Optional[CacheConfig] = None):
        """
        Initialize cache manager
        
        Args:
            namespace: Unique namespace for this cache (e.g., 'news', 'market_data')
            config: Optional cache configuration
        """
        self.namespace = namespace
        self.config = config or CacheConfig()
        self.memory_cache = {}
        self.cache_dir = self.config.base_cache_dir / namespace
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized cache manager for {namespace}")

    def get(
        self,
        key: str,
        deserializer: Optional[Callable[[dict], T]] = None
    ) -> Optional[T]:
        """
        Get data from cache (memory first, then disk)
        
        Args:
            key: Cache key
            deserializer: Optional function to convert dict to desired type
        """
        # Try memory cache first
        if memory_data := self._get_from_memory(key):
            logger.debug(f"Memory cache hit for {self.namespace}:{key}")
            return memory_data

        # Try disk cache
        if disk_data := self._get_from_disk(key, deserializer):
            logger.debug(f"Disk cache hit for {self.namespace}:{key}")
            self._set_in_memory(key, disk_data)
            return disk_data

        logger.debug(f"Cache miss for {self.namespace}:{key}")
        return None

    def set(self, key: str, data: T):
        """Set data in both memory and disk cache"""
        self._set_in_memory(key, data)
        self._set_in_disk(key, data)

    def _get_from_memory(self, key: str) -> Optional[T]:
        """Get data from memory cache if valid"""
        if key not in self.memory_cache:
            return None
            
        entry = self.memory_cache[key]
        if datetime.now() - entry.timestamp > timedelta(seconds=self.config.memory_ttl):
            del self.memory_cache[key]
            return None
            
        return entry.data

    def _get_from_disk(
        self,
        key: str,
        deserializer: Optional[Callable[[dict], T]] = None
    ) -> Optional[T]:
        """Get data from disk cache if valid"""
        cache_file = self._get_cache_file_path(key)
        if not cache_file.exists():
            return None

        try:
            cache_data = json.loads(cache_file.read_text())
            entry = CacheEntry(**cache_data)
            
            if datetime.now() - entry.timestamp > timedelta(seconds=self.config.disk_ttl):
                cache_file.unlink(missing_ok=True)
                return None

            if deserializer:
                return deserializer(entry.data)
            return entry.data

        except Exception as e:
            logger.warning(f"Failed to load disk cache for {key}: {str(e)}")
            return None

    def _set_in_memory(self, key: str, data: T):
        """Set data in memory cache"""
        self.memory_cache[key] = CacheEntry(
            data=data,
            timestamp=datetime.now()
        )

    def _set_in_disk(self, key: str, data: T):
        """Set data in disk cache"""
        try:
            entry = CacheEntry(data=data, timestamp=datetime.now())
            cache_file = self._get_cache_file_path(key)
            cache_file.write_text(json.dumps(json.loads(entry.json()), indent=2))
        except Exception as e:
            logger.warning(f"Failed to save disk cache for {key}: {str(e)}")

    def _get_cache_file_path(self, key: str) -> Path:
        """Get the cache file path for a key"""
        return self.cache_dir / f"{key.lower()}.json"

    def clear(self, key: Optional[str] = None):
        """
        Clear cache entries
        
        Args:
            key: Optional specific key to clear. If None, clears all entries
        """
        if key:
            if key in self.memory_cache:
                del self.memory_cache[key]
            cache_file = self._get_cache_file_path(key)
            cache_file.unlink(missing_ok=True)
        else:
            self.memory_cache.clear()
            for file in self.cache_dir.glob("*.json"):
                file.unlink() 