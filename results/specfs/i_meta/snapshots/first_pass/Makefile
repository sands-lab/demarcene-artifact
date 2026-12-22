FUSE_PKG := $(shell pkg-config --exists fuse3 && echo fuse3 || echo fuse)
CC ?= cc
CFLAGS ?= -O2 -g
CFLAGS += -Wall -Wextra -Wno-unused-parameter -D_FILE_OFFSET_BITS=64 -D_GNU_SOURCE \
          $(shell pkg-config --cflags $(FUSE_PKG))
LDLIBS += $(shell pkg-config --libs $(FUSE_PKG)) -lpthread

all: fs_bin

fs_bin: fs.c
	$(CC) $(CFLAGS) -o $@ fs.c $(LDLIBS)

clean:
	rm -f fs_bin

.PHONY: all clean
