import { describe, it, expect, beforeEach } from "vitest";
import { act, render, screen } from "@testing-library/react";
import DemoBanner from "@/components/DemoBanner";
import { useServer } from "@/api/server";

beforeEach(() => useServer.setState({ mode: "checking", asOf: null, behind: false }));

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
    expect(screen.getByRole("note", { name: /demo notice/i })).toHaveTextContent("Recorded demo, data through 2026-12-24. The live server runs on a free tier and is asleep");
  });

  it("does not call a server asleep that only has old prices", () => {
    useServer.setState({ mode: "recorded", asOf: "2026-12-24", behind: true });
    render(<DemoBanner />);
    expect(screen.getByRole("note")).toHaveTextContent("its prices are older than this recording");
    expect(screen.getByRole("note")).not.toHaveTextContent("asleep");
  });
});
