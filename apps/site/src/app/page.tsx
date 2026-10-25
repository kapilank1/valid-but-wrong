import { Architecture } from "@/components/Architecture";
import { ArmsRace } from "@/components/ArmsRace";
import { Attack } from "@/components/Attack";
import { Engineering } from "@/components/Engineering";
import { Hero } from "@/components/Hero";
import { Ladder } from "@/components/Ladder";
import { Layers } from "@/components/Layers";
import { Limits } from "@/components/Limits";
import { Replay } from "@/components/Replay";
import { Results } from "@/components/Results";
import { SiteFooter } from "@/components/SiteFooter";
import { SiteHeader } from "@/components/SiteHeader";
import { Sources } from "@/components/Sources";
import { Sponsors } from "@/components/Sponsors";
import { Team } from "@/components/Team";

export default function Page() {
  return (
    <>
      <SiteHeader />
      <main id="content">
        <Hero />
        <Attack />
        <Layers />
        <Ladder />
        <ArmsRace />
        <Replay />
        <Results />
        <Engineering />
        <Architecture />
        <Sponsors />
        <Limits />
        <Team />
        <Sources />
      </main>
      <SiteFooter />
    </>
  );
}
