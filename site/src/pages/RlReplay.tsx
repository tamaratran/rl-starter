import { useEffect } from "react";
import { Link, Navigate, useLocation, useParams } from "react-router-dom";
import RunReplay from "../components/RunReplay";
import envSpecs from "../data/envSpecs.json";
import { worldForRoute, worldPath } from "../data/worlds";

const RlReplay = () => {
  const { id = "" } = useParams<{ id: string }>();
  const { search, hash } = useLocation();
  const world = worldForRoute(id);
  const envId = world?.id ?? id;
  const pathname = world ? worldPath(world) : `/env/${id}`;

  useEffect(() => {
    const previous = document.title;
    document.title = `${world?.name ?? "Replay"} replay — Whimsical Bench`;
    return () => {
      document.title = previous;
    };
  }, [world]);

  const spec = envSpecs[envId as keyof typeof envSpecs];
  if (spec && "agent" in spec && spec.agent) {
    return <Navigate to={{ pathname, search, hash }} replace />;
  }

  return (
    <div className="min-h-screen bg-white font-['Noto_Sans',sans-serif] text-[17px] leading-[1.6] text-[#363636]">
      <div className="mx-auto max-w-[1160px] px-5 pb-20 pt-8 md:pt-12">
        <Link
          to={pathname}
          className="inline-flex items-center gap-1.5 rounded-full border border-[#e5e5e5] px-4 py-1.5 text-[15px] text-[#363636] hover:border-[#bbb] hover:text-[#111]"
        >
          ← {world?.name ?? "Environment"}
        </Link>
        <RunReplay env={envId} />
      </div>
    </div>
  );
};

export default RlReplay;
