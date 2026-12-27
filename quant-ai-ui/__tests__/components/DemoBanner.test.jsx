import { describe, it, expect, beforeEach } from "vitest";
import { act, render, screen } from "@testing-library/react";
import DemoBanner from "@/components/DemoBanner";
import { useServer } from "@/api/server";

beforeEach(() => useServer.setState({ mode: "checking", asOf: null }));

describe("DemoBanner", () => {
  it("says nothing while the server is being asked, or when it is up", () => {
    render(<DemoBanner />);
    expect(screen.queryByRole("note")).not.toBeInTheDocument();
    act(() => useServer.setState({ mode: "live" }));
    expect(screen.queryByRole("note")).not.toBeInTheDocument();
  });

  it("says that the answers are recorded, and from which day", () => {
    useServer.setState({ mode: "recorded", asOf: "2026-12-24" });
    render(<DemoBanner />);
    expect(screen.getByRole("note", { name: /demo notice/i })).toHaveTextContent("Recorded demo, data through 2026-12-24.");
  });
});
