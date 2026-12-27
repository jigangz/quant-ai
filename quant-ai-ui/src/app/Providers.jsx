import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { BrowserRouter } from "react-router-dom";
import { useServer } from "@/api/server";

export default function Providers({ children }) {
  const [queryClient] = useState(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: {
            retry: 1,
            staleTime: 10_000,
            refetchOnWindowFocus: false,
          },
        },
      })
  );

  // Live and recorded numbers never share a page: when the source changes, everything is asked for again.
  useEffect(
    () =>
      useServer.subscribe(({ mode }, before) => {
        if (before.mode !== "checking" && mode !== before.mode) queryClient.invalidateQueries();
      }),
    [queryClient]
  );

  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>{children}</BrowserRouter>
    </QueryClientProvider>
  );
}
