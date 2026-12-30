#pragma once
// The flight controller's MAVLink link as dora messages (fcu_url: fake). A recording, translated bag or simulator sends
// what the FCU would send; everything the node sends to the FCU, the drive commands too, comes out for it to act on.

#include <array>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include <mavconn/interface.hpp>
#include <mavlink/v2.0/common/common.hpp>

#include "composite_sensing/dora_io.hpp"

namespace composite_sensing::fcu
{

/** One MAVLink packet, as on the wire. */
inline dm::ArrPtr dora_encode_mavlink(const mavlink::mavlink_message_t & msg, int64_t stamp_ns)
{
  std::array<uint8_t, MAVLINK_MAX_PACKET_LEN> buf;
  const size_t n = mavlink::mavlink_msg_to_send_buffer(buf.data(), &msg);
  return dm::encode(
    "mavlink", {{"stamp_ns", dm::arr_i64(stamp_ns)}, {"msgid", dm::arr_i64(msg.msgid)},
      {"data", dm::arr_nd(buf.data(), n, {static_cast<int64_t>(n)}, "|u1")}});
}

/**
 * Input "raw_mavlink", output "mavlink_tx". Both are mavlink messages. A replay adds shift_ns, by how much it moved the
 * time: a TIMESYNC answer holds the host time of its request, which must move too.
 */
class FakeFcu : public mavconn::MAVConnInterface
{
public:
  FakeFcu(uint8_t system_id, uint8_t component_id)
  : MAVConnInterface(system_id, component_id) {}

  void connect(const ReceivedCb & received, const ClosedCb & closed) override
  {
    message_received_cb = [this, received](const mavlink::mavlink_message_t * msg, mavconn::Framing framing) {
        mavlink::common::msg::TIMESYNC t{};
        if (msg->msgid != t.MSG_ID || shift_ns_ == 0) {
          received(msg, framing);
          return;
        }
        mavlink::mavlink_message_t moved = *msg;
        mavlink::MsgMap in(msg), out(moved);
        t.deserialize(in);
        t.ts1 += shift_ns_;
        t.serialize(out);
        received(&moved, framing);
      };
    port_closed_cb = closed;
    in_ = DoraIo::get().on(
      "raw_mavlink", [this](const dm::Message & m) {
        expect(m, "mavlink");
        shift_ns_ = m.body.has("shift_ns") ? m.body["shift_ns"].i64() : 0;
        const dm::Nd d = m.body["data"].nd();
        std::vector<uint8_t> buf(d.data, d.data + d.nbytes);
        parse_buffer("fake", buf.data(), buf.size(), buf.size());
      });
  }

  void close() override {in_.reset();}
  bool is_open() override {return in_.use_count() > 0;}

  void send_message(const mavlink::mavlink_message_t * message) override
  {
    static rclcpp::Clock clock(RCL_SYSTEM_TIME);
    DoraIo::get().send("mavlink_tx", dora_encode_mavlink(*message, clock.now().nanoseconds()));
  }

  void send_message(const mavlink::Message & message, const uint8_t src_compid) override
  {
    mavlink::mavlink_message_t msg;
    mavlink::MsgMap map(msg);
    const auto info = message.get_message_info();
    message.serialize(map);
    std::lock_guard<std::mutex> lk(tx_mu_);
    mavlink::mavlink_finalize_message_buffer(
      &msg, sys_id, src_compid, get_status_p(), info.min_length, info.length, info.crc_extra);
    send_message(&msg);
  }

  void send_bytes(const uint8_t *, size_t) override {}  // nothing here uses it

private:
  std::mutex tx_mu_;
  int64_t shift_ns_{0};  // dora's input thread only
  std::shared_ptr<void> in_;
};

}  // namespace composite_sensing::fcu
