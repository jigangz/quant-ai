/** "up", "down" or null. The API says "up" / "down"; records of older models hold 1 / 0. */
export const directionOf = (p) => (p === "up" || p === 1 ? "up" : p === "down" || p === 0 ? "down" : null);
