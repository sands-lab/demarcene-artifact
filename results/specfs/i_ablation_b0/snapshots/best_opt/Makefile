CC ?= cc
FUSE_CFLAGS := $(shell pkg-config --cflags fuse3 2>/dev/null || echo -I/usr/include/fuse3)
FUSE_LIBS := $(shell pkg-config --libs fuse3 2>/dev/null || echo -lfuse3)
CFLAGS ?= -O3 -g
CFLAGS += -Wall -Wextra -std=gnu11 -pthread

all: fs_bin

fs_bin: fs.c
	$(CC) $(CFLAGS) $(FUSE_CFLAGS) -o $@ fs.c $(FUSE_LIBS) -pthread

clean:
	rm -f fs_bin

.PHONY: all clean
