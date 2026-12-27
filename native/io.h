// Local transport for the existing Session agent. The setup stream comes
// from disk once. The three fixed batch requests stay in ordinary RAM.
#define SD_LOCAL (-7)
static FILE *sd_init;
static const uint8_t *sd_cursor;
static size_t sd_left, sd_results;
static int sd_allocated;
static int64_t sd_reply[259];
static int sd_read(void *buf, size_t n) {
  if (sd_init)
    return fread(buf, 1, n, sd_init) != n;
  if (n > sd_left)
    return 1;
  memcpy(buf, sd_cursor, n);
  sd_cursor += n;
  sd_left -= n;
  return 0;
}
static int sd_write(const void *buf, size_t n) {
  if (sd_init) {
    if (n == 4) {
      int32_t id;
      memcpy(&id, buf, 4);
      return id != sd_allocated++;
    }
    return n != 1 || *(const unsigned char *)buf != 0;
  }
  if (sd_results || n > sizeof(sd_reply) || n < 32 || n % 8)
    return 1;
  memcpy(sd_reply, buf, n);
  sd_results = n / 8 - 3;
  return 0;
}
