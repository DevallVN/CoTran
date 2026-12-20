"""Cache ảnh/frame/ảnh resize cho CoTran. Không tải tài nguyên từ mạng.

Surface trả về được chia sẻ: bên gọi chỉ blit, không vẽ sửa Surface cache.
Lỗi được log một lần và cache âm; None yêu cầu renderer dùng X/O hoặc nền cũ.
Có thể truyền một Surface fallback cụ thể cho get_image/get_frame.
"""

from collections import OrderedDict
import logging
from pathlib import Path

import pygame


class AssetManager:
    def __init__(self, root=None, scaled_cache_limit=128):
        self.root = Path(root) if root is not None else Path(__file__).resolve().parent / "assets"
        self.root = self.root.resolve()
        if type(scaled_cache_limit) is not int or scaled_cache_limit < 1:
            raise ValueError("scaled_cache_limit phải là số nguyên dương")
        self.scaled_cache_limit = scaled_cache_limit
        self._images = {}
        self._frames = {}
        self._scaled = OrderedDict()
        self._reported = set()
        self.disk_reads = 0

    def _error(self, key, message):
        if key not in self._reported:
            logging.getLogger(__name__).warning("Asset %s: %s", key, message)
            self._reported.add(key)

    def _load(self, name):
        name = str(name)
        if name not in self._images:
            try:
                path = (self.root / name).resolve()
                if not path.is_relative_to(self.root):
                    raise ValueError("đường dẫn nằm ngoài thư mục assets")
                self.disk_reads += 1
                image = pygame.image.load(str(path))
                if pygame.display.get_surface() is not None:
                    image = image.convert_alpha()
                self._images[name] = image
            except (OSError, ValueError, pygame.error) as exc:
                self._error(name, str(exc))
                self._images[name] = None
        return self._images[name]

    def _resize(self, source, size):
        if source is None or size is None:
            return source
        if len(size) != 2 or any(type(value) is not int or value < 1 for value in size):
            raise ValueError("Kích thước ảnh phải là hai số nguyên dương")
        size = tuple(size)
        if source.get_size() == size:
            return source
        key = (id(source), size)
        if key not in self._scaled:
            # Giữ cả source để id không được tái sử dụng khi mục cache còn sống.
            self._scaled[key] = (source, pygame.transform.smoothscale(source, size))
            if len(self._scaled) > self.scaled_cache_limit:
                self._scaled.popitem(last=False)
        else:
            self._scaled.move_to_end(key)
        return self._scaled[key][1]

    def get_image(self, name, *, size=None, fallback=None):
        image = self._load(name)
        return self._resize(image if image is not None else fallback, size)

    def get_frame(self, name, rect, *, size=None, fallback=None):
        rect = tuple(rect)
        if len(rect) != 4 or any(type(value) is not int for value in rect):
            self._error((str(name), repr(rect)), "frame phải gồm 4 số nguyên")
            return self._resize(fallback, size)
        key = (str(name), rect)
        if key not in self._frames:
            sheet = self._load(name)
            frame = None
            bounds = pygame.Rect(rect)
            if sheet is not None:
                if bounds.width < 1 or bounds.height < 1 or not sheet.get_rect().contains(bounds):
                    self._error(key, "frame nằm ngoài sprite sheet hoặc có kích thước không hợp lệ")
                else:
                    frame = sheet.subsurface(bounds).copy()
            self._frames[key] = frame
        frame = self._frames[key]
        return self._resize(frame if frame is not None else fallback, size)

    @property
    def cache_info(self):
        return {"images": len(self._images), "frames": len(self._frames),
                "scaled": len(self._scaled), "disk_reads": self.disk_reads}
