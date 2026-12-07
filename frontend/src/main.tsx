import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, NavLink, Route, Routes } from "react-router-dom";
import AgentEditor from "./pages/AgentEditor";
import Agents from "./pages/Agents";
import { CallDetail, CallsList } from "./pages/Calls";
import Dashboard from "./pages/Dashboard";
import Simulator from "./pages/Simulator";
import TestCall from "./pages/TestCall";
import "./styles.css";

const NAV = [
  ["/", "Dashboard"],
  ["/agents", "Agents"],
  ["/test-call", "Test call"],
  ["/simulator", "Simulator"],
  ["/calls", "Calls"],
] as const;

function App() {
  return (
    <div className="app">
      <nav className="sidebar">
        <div className="brand">☎ Calling Engine</div>
        {NAV.map(([to, text]) => (
          <NavLink key={to} to={to} end={to === "/"}>
            {text}
          </NavLink>
        ))}
        <div className="sidebar-foot muted small">Phase 1 · local</div>
      </nav>
      <main>
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/agents" element={<Agents />} />
          <Route path="/agents/new" element={<AgentEditor />} />
          <Route path="/agents/:id" element={<AgentEditor />} />
          <Route path="/test-call" element={<TestCall />} />
          <Route path="/simulator" element={<Simulator />} />
          <Route path="/calls" element={<CallsList />} />
          <Route path="/calls/:id" element={<CallDetail />} />
          <Route path="*" element={<p>Page not found.</p>} />
        </Routes>
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter>
      <App />
    </BrowserRouter>
  </StrictMode>,
);
