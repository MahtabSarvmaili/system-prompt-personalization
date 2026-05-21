"""Centralized logging setup for Hydra runs and pipeline modules."""

import logging
import sys


class _UTF8StreamHandler(logging.StreamHandler):
    """StreamHandler that writes UTF-8 via the binary buffer (safe on Windows cp1252)."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            stream = self.stream
            if hasattr(stream, "buffer"):
                stream.buffer.write((msg + self.terminator).encode("utf-8", errors="replace"))
                stream.buffer.flush()
            else:
                stream.write(msg + self.terminator)
                self.flush()
        except RecursionError:
            raise
        except Exception:
            self.handleError(record)


def configure_stdio_utf8() -> None:
    """Reconfigure stdout/stderr to UTF-8 when supported."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


def _iter_loggers() -> list[logging.Logger]:
    loggers: list[logging.Logger] = [logging.getLogger()]
    for name in list(logging.root.manager.loggerDict.keys()):
        candidate = logging.getLogger(name)
        if isinstance(candidate, logging.Logger):
            loggers.append(candidate)
    return loggers


def _clone_handler_settings(
    source: logging.Handler, target: logging.Handler
) -> None:
    target.setLevel(source.level)
    target.setFormatter(source.formatter)
    for filt in source.filters:
        target.addFilter(filt)


def _replace_console_stream_handlers(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        if type(handler) is _UTF8StreamHandler:
            continue
        if not isinstance(handler, logging.StreamHandler):
            continue
        if isinstance(handler, logging.FileHandler):
            continue
        if handler.stream not in (sys.stdout, sys.stderr):
            continue
        replacement = _UTF8StreamHandler(handler.stream)
        _clone_handler_settings(handler, replacement)
        logger.removeHandler(handler)
        handler.close()
        logger.addHandler(replacement)


def _replace_file_handlers(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        if not isinstance(handler, logging.FileHandler):
            continue
        if getattr(handler, "encoding", None) == "utf-8":
            continue
        replacement = logging.FileHandler(
            handler.baseFilename,
            mode=handler.mode,
            encoding="utf-8",
            delay=handler.delay,
        )
        _clone_handler_settings(handler, replacement)
        logger.removeHandler(handler)
        handler.close()
        logger.addHandler(replacement)


def configure_logging() -> None:
    """Make console and file logging safe for Unicode (notably Windows cp1252)."""
    configure_stdio_utf8()
    for logger in _iter_loggers():
        _replace_console_stream_handlers(logger)
        _replace_file_handlers(logger)
