import { motion } from "framer-motion";

export default function GlassCard({
  children,
  className = "",
  hover = true,
  delay = 0,
}) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35, delay }}
      className={`glass-card rounded-2xl p-5 transition-all duration-300 ${
        hover ? "glass-card-hover" : ""
      } ${className}`}
    >
      {children}
    </motion.div>
  );
}
