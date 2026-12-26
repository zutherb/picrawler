// SPDX-License-Identifier: GPL-2.0
/*
 * Slows every CPU of the VM down to about the duck's Cortex-A55: each core is
 * forced idle for a fixed share of every period. Per core, not in total, so a
 * single thread is as slow as on the robot. The hypervisor sees an idle core,
 * so the host is not loaded by it (a spinning task would be).
 *
 *   insmod slowcpu.ko run_us=125 period_us=2000
 *   echo 100 > /sys/module/slowcpu/parameters/run_us     (0 or >= period: full speed)
 */
#include <linux/cpu.h>
#include <linux/hrtimer.h>
#include <linux/kthread.h>
#include <linux/module.h>
#include <linux/sched.h>

static unsigned int run_us = 125;
module_param(run_us, uint, 0644);
static unsigned int period_us = 2000;
module_param(period_us, uint, 0644);

static struct task_struct *threads[NR_CPUS];

static int slowcpu(void *unused)
{
	sched_set_fifo(current);
	while (!kthread_should_stop()) {
		unsigned int run = READ_ONCE(run_us), period = READ_ONCE(period_us);
		bool on = run >= 10 && run < period && period <= 20000;
		ktime_t t = on ? ns_to_ktime(run * 1000ULL) : ms_to_ktime(100);

		/* everybody else's turn */
		set_current_state(TASK_INTERRUPTIBLE);
		if (!kthread_should_stop())
			schedule_hrtimeout_range(&t, 1000, HRTIMER_MODE_REL);
		__set_current_state(TASK_RUNNING);
		if (on && !kthread_should_stop())
			play_idle_precise((period - run) * 1000ULL, U64_MAX);
	}
	return 0;
}

static void stop_all(void)
{
	int cpu;

	for_each_possible_cpu(cpu)
		if (threads[cpu])
			kthread_stop(threads[cpu]);
}

static int __init slowcpu_init(void)
{
	int cpu;

	for_each_online_cpu(cpu) {
		struct task_struct *t = kthread_create(slowcpu, NULL, "slowcpu/%d", cpu);

		if (IS_ERR(t)) {
			stop_all();
			return PTR_ERR(t);
		}
		kthread_bind(t, cpu);
		threads[cpu] = t;
		wake_up_process(t);
	}
	return 0;
}

static void __exit slowcpu_exit(void)
{
	stop_all();
}

module_init(slowcpu_init);
module_exit(slowcpu_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Slow the VM's CPUs down to a Cortex-A55");
