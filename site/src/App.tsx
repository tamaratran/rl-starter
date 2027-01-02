import { BrowserRouter, Link, Route, Routes } from "react-router-dom";
import RlEnv from "./pages/RlEnv";
import RlHome from "./pages/RlHome";
import RlReplay from "./pages/RlReplay";

const NotFound = () => (
  <div className="flex min-h-screen flex-col items-center justify-center gap-4 bg-[#f4f4f5] text-[#111]">
    <p className="text-[17px]">Page not found</p>
    <Link to="/" className="rounded-full bg-[#363636] px-5 py-2 text-[15px] text-white hover:bg-[#222]">
      Whimsical Bench
    </Link>
  </div>
);

const App = () => (
  <BrowserRouter>
    <Routes>
      <Route path="/" element={<RlHome />} />
      <Route path="/rl" element={<RlHome />} />
      <Route path="/whimsy-bench" element={<RlHome />} />
      <Route path="/env/:id" element={<RlEnv />} />
      <Route path="/env/:id/replay" element={<RlReplay />} />
      <Route path="/rl/:id" element={<RlEnv />} />
      <Route path="/whimsy-bench/:id" element={<RlEnv />} />
      <Route path="*" element={<NotFound />} />
    </Routes>
  </BrowserRouter>
);

export default App;
