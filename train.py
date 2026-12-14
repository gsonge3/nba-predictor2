import nbalib

print("Step 1: pulling the latest games...")
try:
    n = nbalib.update_data()
    print(f"  Updated the current season ({n} rows).")
except Exception as e:
    print(f"  Couldn't update the data ({e}).")
    print("  Carrying on with the games_all.csv you already have.")

print("\nStep 2: testing the model on seasons it never trained on...")
nbalib.evaluate()

print("\nStep 3: training the final model on all games...")
nbalib.train_final()

print("\nStep 4: saving the upcoming schedule (this is what the online version reads)...")
try:
    n = nbalib.save_schedule()
    print(f"  Saved schedule.json ({n} days with games in the next 10 days).")
except Exception as e:
    print(f"  Couldn't get the schedule ({e}).")
    print("  The app still works: use its 'Any matchup' tab to pick teams yourself.")

print("\nDone. Start the app with:  py -m streamlit run app.py")
