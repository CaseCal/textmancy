from abc import ABC, abstractmethod
from itertools import groupby
from typing import Optional


class Segmentor(ABC):
    """
    Class for segmenting text into various organizational units, such as chapters, paragraphs,
    sentences, scenes, etc.
    """

    def __init__(self, max_length: Optional[int] = None, handle_length: str = "split") -> None:
        self._max_length = max_length
        allowed_handle_lengths = ["split", "truncate", "raise"]
        if handle_length not in allowed_handle_lengths:
            raise ValueError("handle_length must be one of {}".format(allowed_handle_lengths))
        self._handle_length = handle_length

    @abstractmethod
    def _segment(self, text: str) -> list[str]:
        """
        Segments the given text into organizational units. Override this for
        specific implementations
        """
        pass  # pragma: no cover

    def segment(self, text: str) -> list[str]:
        """
        Segments the given text into organizational units.
        """
        text_segments = self._segment(text)
        return self._handle_max_length(text_segments)

    def _handle_max_length(self, text_segments: list[str]) -> list[str]:
        """
        Splits the text into segments of the maximum length.
        """
        if self._max_length is None:
            return text_segments

        segments = []
        for i, segment in enumerate(text_segments):
            if len(segment) > self._max_length:
                if self._handle_length == "split":
                    segments.extend((segment[0 : self._max_length], segment[self._max_length :]))
                elif self._handle_length == "truncate":
                    segments.append(segment[: self._max_length])
                elif self._handle_length == "raise":
                    raise ValueError(
                        f"Segment {i} length {len(segment)} "
                        f"exceeds maximum length {self._max_length}"
                    )
            else:
                segments.append(segment)

        return segments


class ParagraphSegmentor(Segmentor):
    """
    Treat each nonempty line as a paragraph by default. For hard-wrapped text,
    mode="blank_line" joins consecutive nonblank lines with a space.
    """

    def __init__(
        self,
        max_length: Optional[int] = None,
        handle_length: str = "split",
        *,
        mode: str = "newline",
    ) -> None:
        super().__init__(max_length, handle_length)
        if mode not in ("newline", "blank_line"):
            raise ValueError("mode must be 'newline' or 'blank_line'")
        self._mode = mode

    def _segment(self, text: str) -> list[str]:
        if self._mode == "newline":
            return [p for p in text.split("\n") if p]

        lines = (line.strip() for line in text.splitlines())
        return [" ".join(group) for nonblank, group in groupby(lines, bool) if nonblank]


class PageSegmentor(Segmentor):
    """
    Group paragraphs into pages of 10 by default. The mode is passed to ParagraphSegmentor.
    """

    def __init__(self, paragraphs_per_page: int = 10, *, mode: str = "newline", **kwargs) -> None:
        super().__init__(**kwargs)
        self._paragraphs_per_page = paragraphs_per_page
        self._paragraph_segmentor = ParagraphSegmentor(mode=mode)

    def _segment(self, text: str) -> list[str]:
        """
        Segments the given text into pages.
        """
        paragraphs = self._paragraph_segmentor.segment(text)
        return [
            "\n".join(paragraphs[i : i + self._paragraphs_per_page])
            for i in range(0, len(paragraphs), self._paragraphs_per_page)
        ]
