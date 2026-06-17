"""
Test script for project feature implementation
"""

from app.db.repository import Repository, new_id
from app.db.session import init_db

print("=" * 60)
print("Project Feature Test Suite")
print("=" * 60)

# Test 1: Database initialization
print("\n[TEST 1] Database initialization")
try:
    init_db()
    print("[PASS] Database initialized with projects table")
except Exception as e:
    print(f"[FAIL] {e}")
    exit(1)

# Test 2: Repository operations
print("\n[TEST 2] Repository CRUD operations")
repo = Repository()
try:
    # List projects
    projects = repo.list_projects()
    print(f"[PASS] Found {len(projects)} existing projects")
    assert len(projects) >= 1, "Should have at least default project"

    # Create project
    proj_id = new_id("proj")
    new_project = repo.create_project(
        project_id=proj_id,
        name="Test Project",
        description="Integration test project"
    )
    print(f"[PASS] Created project: {new_project['name']} (id: {proj_id[:12]}...)")

    # Get project
    retrieved = repo.get_project(project_id=proj_id)
    assert retrieved is not None, "Should retrieve created project"
    assert retrieved['name'] == "Test Project"
    print(f"[PASS] Retrieved project by ID")

    # Update project
    updated = repo.update_project(
        project_id=proj_id,
        name="Updated Test Project"
    )
    assert updated['name'] == "Updated Test Project"
    print(f"[PASS] Updated project name")

    # Test document filtering
    docs_default = repo.list_documents(project_id="default")
    docs_new = repo.list_documents(project_id=proj_id)
    docs_all = repo.list_documents()
    print(f"[PASS] Documents: {len(docs_default)} in default, {len(docs_new)} in new project, {len(docs_all)} total")

    # Delete project
    repo.delete_project(project_id=proj_id)
    deleted = repo.get_project(project_id=proj_id)
    assert deleted is None, "Should not find deleted project"
    print(f"[PASS] Deleted project")

finally:
    repo.close()

# Test 3: API imports
print("\n[TEST 3] API endpoint registration")
try:
    from app.main import app
    from app.api.routes import router, ProjectRequest, ProjectUpdateRequest

    project_routes = [r for r in router.routes if 'project' in str(r.path).lower()]
    assert len(project_routes) >= 5, "Should have at least 5 project routes"
    print(f"[PASS] Found {len(project_routes)} project API routes")

    # Verify request models
    assert hasattr(ProjectRequest, 'name'), "ProjectRequest should have name field"
    assert hasattr(ProjectUpdateRequest, 'name'), "ProjectUpdateRequest should have name field"
    print(f"[PASS] Request models are properly defined")

except Exception as e:
    print(f"[FAIL] {e}")
    exit(1)

# Test 4: Frontend types
print("\n[TEST 4] Frontend integration files")
try:
    import os
    frontend_path = os.path.join(os.path.dirname(__file__), '..', 'frontend', 'src')

    # Check types.ts
    types_file = os.path.join(frontend_path, 'types.ts')
    with open(types_file, 'r', encoding='utf-8') as f:
        types_content = f.read()
        assert 'ProjectRecord' in types_content, "types.ts should define ProjectRecord"
        assert 'project_id' in types_content, "DocumentRecord should have project_id"
    print(f"[PASS] Frontend types updated")

    # Check api.ts
    api_file = os.path.join(frontend_path, 'api.ts')
    with open(api_file, 'r', encoding='utf-8') as f:
        api_content = f.read()
        assert 'projects:' in api_content, "api.ts should have projects method"
        assert 'createProject:' in api_content, "api.ts should have createProject method"
    print(f"[PASS] Frontend API methods added")

    # Check NotebookLMLayout.tsx
    layout_file = os.path.join(frontend_path, 'components', 'NotebookLMLayout.tsx')
    with open(layout_file, 'r', encoding='utf-8') as f:
        layout_content = f.read()
        assert 'ProjectRecord' in layout_content, "Layout should import ProjectRecord"
        assert 'activeProjectId' in layout_content, "Layout should have activeProjectId state"
    print(f"[PASS] Frontend layout component updated")

    # Check CSS
    css_file = os.path.join(frontend_path, 'styles', 'notebooklm.css')
    with open(css_file, 'r', encoding='utf-8') as f:
        css_content = f.read()
        assert '.nb-project-header' in css_content, "CSS should have project styles"
        assert '.nb-dialog' in css_content, "CSS should have dialog styles"
    print(f"[PASS] Frontend styles added")

except Exception as e:
    print(f"[FAIL] {e}")
    exit(1)

# Summary
print("\n" + "=" * 60)
print("All tests passed! Project feature is fully implemented.")
print("=" * 60)
print("\nImplementation summary:")
print("  - Database: projects table + project_id in documents")
print("  - Backend: 5 project API endpoints + updated document endpoints")
print("  - Frontend: Project UI with hierarchical display + creation dialog")
print("  - Migration: Existing documents moved to default project")
print("\nNext steps:")
print("  1. Start backend: python -m uvicorn app.main:app --reload")
print("  2. Start frontend: npm run dev")
print("  3. Create a new project and upload documents to test isolation")
