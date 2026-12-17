import React from 'react';
import { Outlet, useMatch } from 'react-router-dom';
import { Navbar } from './Navbar';

export const AppLayout: React.FC = () => {
  // The 3D workspace needs the full width; every other page reads better in a column.
  const isWorkspace = Boolean(useMatch('/inspections/:id'));
  return (
    <div className="min-h-screen flex flex-col">
      <Navbar />
      <main className={`flex-1 w-full mx-auto ${isWorkspace ? 'px-3 sm:px-5 py-4' : 'max-w-6xl px-5 sm:px-6 py-8 md:py-10'}`}>
        <Outlet />
      </main>
      {!isWorkspace && (
        <footer className="border-t border-line py-5 text-xs text-muted">
          <div className="max-w-6xl mx-auto px-5 sm:px-6 flex flex-col sm:flex-row justify-between gap-1">
            <span>Surface — calibrated stereo to metric 3D, on a distributed worker cluster.</span>
            <span>Geometry is measured; findings are indicators, not certification.</span>
          </div>
        </footer>
      )}
    </div>
  );
};
