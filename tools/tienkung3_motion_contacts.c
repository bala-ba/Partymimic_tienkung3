// Scan reference poses in MuJoCo without stepping physics. The training geoms,
// masks, pairs, excludes and the single scene plane determine the contacts.
#include <mujoco/mujoco.h>

void motion_contacts(const mjModel *model, mjData *data, const double *qpos,
                     int frames, int floor_id, double *depth, int *geoms) {
  for (int frame = 0; frame < frames; ++frame) {
    mju_copy(data->qpos, qpos + frame * model->nq, model->nq);
    mj_kinematics(model, data);
    mj_collision(model, data);
    for (int i = 0; i < data->ncon; ++i) {
      const mjContact *c = &data->contact[i];
      int self = c->geom[0] != floor_id && c->geom[1] != floor_id;
      int k = 2 * frame + self;
      if (-c->dist > depth[k]) {
        depth[k] = -c->dist;
        geoms[2*k] = c->geom[0];
        geoms[2*k+1] = c->geom[1];
      }
    }
  }
}
