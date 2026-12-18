"use client";

import { useState, useEffect, useMemo, useRef } from "react";
import { motion, useTransform, useSpring, useMotionValue } from "framer-motion";

export type AnimationPhase = "scatter" | "line" | "circle" | "bottom-strip";

interface HeroCard { title: string; subtitle: string; from: string; to: string }

const CARDS: HeroCard[] = [
  { title: "Diwali", subtitle: "Ashwin Amavasya", from: "#f59f00", to: "#d9480f" },
  { title: "Dhanteras", subtitle: "Krishna Trayodashi", from: "#fcc419", to: "#e67700" },
  { title: "Holi", subtitle: "Phalguna Purnima", from: "#e64980", to: "#7048e8" },
  { title: "Raksha Bandhan", subtitle: "Shravana Purnima", from: "#f06595", to: "#c2255c" },
  { title: "Ganesh Chaturthi", subtitle: "Bhadrapada Shukla 4", from: "#ff922b", to: "#e8590c" },
  { title: "Navratri", subtitle: "Ashwin Shukla 1", from: "#be4bdb", to: "#862e9c" },
  { title: "Dussehra", subtitle: "Ashwin Shukla 10", from: "#fa5252", to: "#c92a2a" },
  { title: "Karva Chauth", subtitle: "Krishna Chaturthi", from: "#f03e3e", to: "#a61e4d" },
  { title: "Bhai Dooj", subtitle: "Kartika Shukla 2", from: "#ff8787", to: "#e8590c" },
  { title: "Eid-ul-Fitr", subtitle: "Islamic calendar", from: "#38d9a9", to: "#0b7285" },
  { title: "Akshaya Tritiya", subtitle: "Vaishakha Shukla 3", from: "#ffd43b", to: "#f08c00" },
  { title: "Makar Sankranti", subtitle: "Sun enters Makara", from: "#4dabf7", to: "#1864ab" },
  { title: "Janmashtami", subtitle: "Krishna Ashtami", from: "#4c6ef5", to: "#364fc7" },
  { title: "Chhath Puja", subtitle: "Kartika Shukla 6", from: "#ffa94d", to: "#d9480f" },
  { title: "Dev Uthani", subtitle: "Wedding season opens", from: "#69db7c", to: "#2b8a3e" },
  { title: "Wedding Season", subtitle: "Shubh muhurat window", from: "#f783ac", to: "#ae3ec9" },
  { title: "Kharmas", subtitle: "Weddings pause", from: "#868e96", to: "#343a40" },
  { title: "Chaturmas", subtitle: "Jul to Nov pause", from: "#74c0fc", to: "#495057" },
  { title: "Pitru Paksha", subtitle: "16-day slowdown", from: "#adb5bd", to: "#495057" },
  { title: "Christmas", subtitle: "Dec 25", from: "#51cf66", to: "#c92a2a" },
];

const tile = (c: HeroCard) => {
  const svg = `<svg xmlns='http://www.w3.org/2000/svg' width='240' height='340' viewBox='0 0 240 340'>
<defs><linearGradient id='g' x1='0' y1='0' x2='1' y2='1'><stop offset='0' stop-color='${c.from}'/><stop offset='1' stop-color='${c.to}'/></linearGradient></defs>
<rect width='240' height='340' fill='url(#g)'/><circle cx='120' cy='115' r='48' fill='white' fill-opacity='.18'/>
<circle cx='120' cy='115' r='26' fill='white' fill-opacity='.25'/>
<text x='120' y='214' font-family='Arial,sans-serif' font-size='25' font-weight='700' fill='white' text-anchor='middle'>${c.title}</text>
<text x='120' y='244' font-family='Arial,sans-serif' font-size='15' fill='white' fill-opacity='.85' text-anchor='middle'>${c.subtitle}</text></svg>`;
  return `data:image/svg+xml;utf8,${encodeURIComponent(svg)}`;
};
const IMAGES = CARDS.map(tile);

interface FlipCardProps {
  src: string;
  label: string;
  target: { x: number; y: number; rotation: number; scale: number; opacity: number };
}

const IMG_WIDTH = 60;
const IMG_HEIGHT = 85;

function FlipCard({ src, label, target }: FlipCardProps) {
  return (
    <motion.div
      animate={{ x: target.x, y: target.y, rotate: target.rotation, scale: target.scale, opacity: target.opacity }}
      transition={{ type: "spring", stiffness: 40, damping: 15 }}
      style={{ position: "absolute", width: IMG_WIDTH, height: IMG_HEIGHT, transformStyle: "preserve-3d", perspective: "1000px" }}
      className="cursor-pointer group"
    >
      <motion.div
        className="relative h-full w-full"
        style={{ transformStyle: "preserve-3d" }}
        transition={{ duration: 0.6, type: "spring", stiffness: 260, damping: 20 }}
        whileHover={{ rotateY: 180 }}
      >
        <div className="absolute inset-0 h-full w-full overflow-hidden rounded-xl shadow-lg bg-gray-200" style={{ backfaceVisibility: "hidden" }}>
          <img src={src} alt={label} className="h-full w-full object-cover" />
        </div>
        <div
          className="absolute inset-0 h-full w-full overflow-hidden rounded-xl shadow-lg bg-gray-900 flex flex-col items-center justify-center p-2 border border-gray-700"
          style={{ backfaceVisibility: "hidden", transform: "rotateY(180deg)" }}
        >
          <p className="text-[7px] font-bold text-orange-400 uppercase tracking-widest mb-1">Calendar signal</p>
          <p className="text-[9px] font-medium text-white text-center leading-tight">{label}</p>
        </div>
      </motion.div>
    </motion.div>
  );
}

const TOTAL_IMAGES = IMAGES.length;
const MAX_SCROLL = 3000;
const lerp = (a: number, b: number, t: number) => a * (1 - t) + b * t;

export default function IntroAnimation() {
  const [introPhase, setIntroPhase] = useState<AnimationPhase>("scatter");
  const [containerSize, setContainerSize] = useState({ width: 0, height: 0 });
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!containerRef.current) return;
    const observer = new ResizeObserver((entries) => {
      for (const e of entries) setContainerSize({ width: e.contentRect.width, height: e.contentRect.height });
    });
    observer.observe(containerRef.current);
    setContainerSize({ width: containerRef.current.offsetWidth, height: containerRef.current.offsetHeight });
    return () => observer.disconnect();
  }, []);

  const virtualScroll = useMotionValue(0);
  const scrollRef = useRef(0);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const clamp = (v: number) => Math.min(Math.max(v, 0), MAX_SCROLL);
    const handleWheel = (e: WheelEvent) => {
      // Let the page scroll normally once the hero animation has finished / is back at the start
      const atEnd = scrollRef.current >= MAX_SCROLL && e.deltaY > 0;
      const atStart = scrollRef.current <= 0 && e.deltaY < 0;
      if (atEnd || atStart) return;
      e.preventDefault();
      scrollRef.current = clamp(scrollRef.current + e.deltaY);
      virtualScroll.set(scrollRef.current);
    };
    let touchStartY = 0;
    const handleTouchStart = (e: TouchEvent) => { touchStartY = e.touches[0].clientY; };
    const handleTouchMove = (e: TouchEvent) => {
      const y = e.touches[0].clientY;
      const delta = touchStartY - y;
      touchStartY = y;
      const atEnd = scrollRef.current >= MAX_SCROLL && delta > 0;
      const atStart = scrollRef.current <= 0 && delta < 0;
      if (atEnd || atStart) return;
      e.preventDefault();
      scrollRef.current = clamp(scrollRef.current + delta);
      virtualScroll.set(scrollRef.current);
    };
    container.addEventListener("wheel", handleWheel, { passive: false });
    container.addEventListener("touchstart", handleTouchStart, { passive: false });
    container.addEventListener("touchmove", handleTouchMove, { passive: false });
    return () => {
      container.removeEventListener("wheel", handleWheel);
      container.removeEventListener("touchstart", handleTouchStart);
      container.removeEventListener("touchmove", handleTouchMove);
    };
  }, [virtualScroll]);

  const morphProgress = useTransform(virtualScroll, [0, 600], [0, 1]);
  const smoothMorph = useSpring(morphProgress, { stiffness: 40, damping: 20 });
  const scrollRotate = useTransform(virtualScroll, [600, 3000], [0, 360]);
  const smoothScrollRotate = useSpring(scrollRotate, { stiffness: 40, damping: 20 });

  const mouseX = useMotionValue(0);
  const smoothMouseX = useSpring(mouseX, { stiffness: 30, damping: 20 });
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const onMove = (e: MouseEvent) => {
      const rect = container.getBoundingClientRect();
      mouseX.set(((e.clientX - rect.left) / rect.width * 2 - 1) * 100);
    };
    container.addEventListener("mousemove", onMove);
    return () => container.removeEventListener("mousemove", onMove);
  }, [mouseX]);

  useEffect(() => {
    const t1 = setTimeout(() => setIntroPhase("line"), 500);
    const t2 = setTimeout(() => setIntroPhase("circle"), 2500);
    return () => { clearTimeout(t1); clearTimeout(t2); };
  }, []);

  const scatterPositions = useMemo(
    () => IMAGES.map(() => ({
      x: (Math.random() - 0.5) * 1500, y: (Math.random() - 0.5) * 1000,
      rotation: (Math.random() - 0.5) * 180, scale: 0.6, opacity: 0,
    })), []);

  const [morphValue, setMorphValue] = useState(0);
  const [rotateValue, setRotateValue] = useState(0);
  const [parallaxValue, setParallaxValue] = useState(0);
  useEffect(() => {
    const a = smoothMorph.on("change", setMorphValue);
    const b = smoothScrollRotate.on("change", setRotateValue);
    const c = smoothMouseX.on("change", setParallaxValue);
    return () => { a(); b(); c(); };
  }, [smoothMorph, smoothScrollRotate, smoothMouseX]);

  const contentOpacity = useTransform(smoothMorph, [0.8, 1], [0, 1]);
  const contentY = useTransform(smoothMorph, [0.8, 1], [20, 0]);

  return (
    <div ref={containerRef} className="relative w-full h-full bg-[#FAFAFA] overflow-hidden">
      <div className="flex h-full w-full flex-col items-center justify-center">
        <div className="absolute z-0 flex flex-col items-center justify-center text-center pointer-events-none top-1/2 -translate-y-1/2 px-4">
          <motion.h1
            initial={{ opacity: 0, y: 20, filter: "blur(10px)" }}
            animate={introPhase === "circle" && morphValue < 0.5
              ? { opacity: 1 - morphValue * 2, y: 0, filter: "blur(0px)" }
              : { opacity: 0, filter: "blur(10px)" }}
            transition={{ duration: 1 }}
            className="text-2xl font-medium tracking-tight text-gray-800 md:text-4xl"
          >
            Indian demand moves with the moon.
          </motion.h1>
          <motion.p
            initial={{ opacity: 0 }}
            animate={introPhase === "circle" && morphValue < 0.5 ? { opacity: 0.5 - morphValue } : { opacity: 0 }}
            transition={{ duration: 1, delay: 0.2 }}
            className="mt-4 text-xs font-bold tracking-[0.2em] text-gray-500"
          >
            SCROLL TO EXPLORE
          </motion.p>
        </div>

        <motion.div
          style={{ opacity: contentOpacity, y: contentY }}
          className="absolute top-[10%] z-10 flex flex-col items-center justify-center text-center pointer-events-none px-4"
        >
          <h2 className="text-3xl md:text-5xl font-semibold text-gray-900 tracking-tight mb-4">
            Forecast India's festive demand
          </h2>
          <p className="text-sm md:text-base text-gray-600 max-w-lg leading-relaxed">
            Diwali, Dhanteras, Navratri and the wedding season shift every year.
            <br className="hidden md:block" />
            Hover a card, keep scrolling, then read on.
          </p>
        </motion.div>

        <div className="relative flex items-center justify-center w-full h-full">
          {IMAGES.map((src, i) => {
            let target = { x: 0, y: 0, rotation: 0, scale: 1, opacity: 1 };
            if (introPhase === "scatter") {
              target = scatterPositions[i];
            } else if (introPhase === "line") {
              const spacing = 70;
              target = { x: i * spacing - (TOTAL_IMAGES * spacing) / 2, y: 0, rotation: 0, scale: 1, opacity: 1 };
            } else {
              const isMobile = containerSize.width < 768;
              const minDim = Math.min(containerSize.width, containerSize.height);
              const circleRadius = Math.min(minDim * 0.35, 350);
              const circleAngle = (i / TOTAL_IMAGES) * 360;
              const cr = (circleAngle * Math.PI) / 180;
              const circlePos = { x: Math.cos(cr) * circleRadius, y: Math.sin(cr) * circleRadius, rotation: circleAngle + 90 };

              const baseRadius = Math.min(containerSize.width, containerSize.height * 1.5);
              const arcRadius = baseRadius * (isMobile ? 1.4 : 1.1);
              const arcApexY = containerSize.height * (isMobile ? 0.35 : 0.25);
              const arcCenterY = arcApexY + arcRadius;
              const spread = isMobile ? 100 : 130;
              const startAngle = -90 - spread / 2;
              const step = spread / (TOTAL_IMAGES - 1);
              const progress = Math.min(Math.max(rotateValue / 360, 0), 1);
              const angle = startAngle + i * step - progress * spread * 0.8;
              const ar = (angle * Math.PI) / 180;
              const arcPos = {
                x: Math.cos(ar) * arcRadius + parallaxValue,
                y: Math.sin(ar) * arcRadius + arcCenterY,
                rotation: angle + 90,
                scale: isMobile ? 1.4 : 1.8,
              };
              target = {
                x: lerp(circlePos.x, arcPos.x, morphValue),
                y: lerp(circlePos.y, arcPos.y, morphValue),
                rotation: lerp(circlePos.rotation, arcPos.rotation, morphValue),
                scale: lerp(1, arcPos.scale, morphValue),
                opacity: 1,
              };
            }
            return <FlipCard key={i} src={src} label={CARDS[i].title} target={target} />;
          })}
        </div>
      </div>
    </div>
  );
}
