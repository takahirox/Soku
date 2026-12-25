// Only opt-in prefill experiments request this feature. A subgroup ID is
// needed to index partials without inferring membership from local IDs.
export function subgroupWidth(info) {
  return info.subgroupMinSize >= 32 ? 32 : info.subgroupMinSize >= 16 ? 16 : 0
}

export const subgroupSum = `
enable subgroups;
var<workgroup> partial: array<f32, 64>;
fn sum64(id: u32, count: u32, value: f32) -> f32 {
  let sum = subgroupAdd(value);
  if (subgroupElect()) { partial[id] = sum; }
  workgroupBarrier();
  var total = 0.0;
  for (var i = 0u; i < count; i++) { total += partial[i]; }
  return total;
}`
