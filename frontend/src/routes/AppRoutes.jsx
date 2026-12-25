import React, { Suspense, lazy } from 'react';
import { Routes, Route, Navigate, useLocation } from 'react-router-dom';
import { useAuth } from '../context/AuthContext';
import { AppLayout } from '../layouts/AppLayout';
import { Loader2 } from 'lucide-react';

const Login = lazy(() => import('../pages/Login').then((m) => ({ default: m.Login })));
const Register = lazy(() => import('../pages/Register').then((m) => ({ default: m.Register })));
const Dashboard = lazy(() => import('../pages/Dashboard').then((m) => ({ default: m.Dashboard })));
const StudyMaterials = lazy(() => import('../pages/StudyMaterials').then((m) => ({ default: m.StudyMaterials })));
const AIStudyChat = lazy(() => import('../pages/AIStudyChat').then((m) => ({ default: m.AIStudyChat })));
const VisualLearningStudio = lazy(() => import('../pages/VisualLearningStudio').then((m) => ({ default: m.VisualLearningStudio })));

const FullPageSpinner = () => (
  <div className="h-screen w-full flex items-center justify-center bg-background-light dark:bg-background-dark">
    <Loader2 className="h-8 w-8 animate-spin text-primary" />
  </div>
);

/**
 * Protected Route Component
 * Redirects unauthenticated users to /login
 */
export const ProtectedRoute = ({ children }) => {
  const { isAuthenticated, loading } = useAuth();
  const location = useLocation();

  if (loading) {
    return <FullPageSpinner />;
  }

  if (!isAuthenticated) {
    return <Navigate to="/login" state={{ from: location }} replace />;
  }

  return children;
};

/**
 * Public Route Component
 * Redirects authenticated users away from /login & /register to /
 */
export const PublicRoute = ({ children }) => {
  const { isAuthenticated, loading } = useAuth();

  if (loading) {
    return <FullPageSpinner />;
  }

  if (isAuthenticated) {
    return <Navigate to="/" replace />;
  }

  return children;
};

export const AppRoutes = () => {
  return (
    <Suspense fallback={<FullPageSpinner />}>
      <Routes>
        {/* Public Authentication Routes */}
        <Route
          path="/login"
          element={
            <PublicRoute>
              <Login />
            </PublicRoute>
          }
        />
        <Route
          path="/register"
          element={
            <PublicRoute>
              <Register />
            </PublicRoute>
          }
        />

        {/* Protected Student Workspace Routes */}
        <Route
          path="/"
          element={
            <ProtectedRoute>
              <AppLayout />
            </ProtectedRoute>
          }
        >
          <Route index element={<Dashboard />} />
          <Route path="materials" element={<StudyMaterials />} />
          <Route path="chat" element={<AIStudyChat />} />
          <Route path="studio" element={<VisualLearningStudio />} />
          <Route path="visual-studio" element={<VisualLearningStudio />} />
        </Route>

        {/* Fallback */}
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Suspense>
  );
};

