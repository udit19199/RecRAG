Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 4 items.

=== ITEM id=022c9e5ffc2301c9 ===
Gold sentences and facts:
Sentence 0: No . overall No. in season Title Directed by Written by Original air date U.S. viewers ( millions ) `` Pilot '' Adam Davidson Robert Kirkman & Dave Erickson August 23 , 2015 ( 2015 - 08 - 23 ) 10.13 Nick awakens in a heroin den in an abandoned church , to find his girlfriend Gloria eating a corpse . While fleeing , he is hit by a car and hospitalized . The doctor tells Madison and Travis that Nick 's claims about the incident are heroin hallucinations , but Travis believes Nick after visiting the church himself . Alicia becomes more worried about Nick 's chemical dependency . The next day , school closes early due to the high levels of absenteeism and rumors of an epidemic . Nick escapes from the hospital and meets with Calvin , hoping to learn if the drugs Calvin sold him caused him to hallucinate in the church . Calvin tries to kill Nick to prevent him from exposing Calvin as a drug dealer or impugning the quality of his drugs . In the ensuing struggle , Calvin is mortally shot . After Travis and Madison arrive , the zombified Calvin attacks them . Nick runs over Calvin repeatedly with Travis ' truck , and the three watch in disbelief as the mutilated Calvin is still able to turn his head towards them . `` So Close , Yet So Far '' Adam Davidson Marco Ramirez August 30 , 2015 ( 2015 - 08 - 30 ) 8.18 After the run - in with zombified Calvin , Nick , Madison , and Travis choose to flee to the desert , and they want Alicia , Liza , and Chris to follow . Alicia finds Matt ill in his disheveled house . Travis arrives and sees a bite on Matt , who convinces Alicia to leave . The group returns to Madison 's home to gather supplies . Nick suffers from heroin withdrawal , so Madison drives to her school to get him Oxycodone . There , she encounters Tobias scavenging food . A zombified Artie tries to bite Tobias , so Madison kills Artie and drives Tobias home . Chris ' bus is trapped in a traffic jam caused by a zombie shooting by the police . He films the event and joins in a protest against that and other recent fatal police shootings , when Travis and Liza meet up with him . A riot erupts after police shoot down another zombie , but the three Manawas find refuge with the Salazars in their gated barbershop - home . Travis tells Madison to take the kids to the desert without him ; he will catch up . Alicia witnesses her zombified neighbor , Mr. Dawson , attacking Mrs. Cruz across the street , but Madison prevents her from intervening . The group inside the barbershop remains trapped , while the riot outside intensifies . `` The Dog '' Adam Davidson Jack LoGiudice September 13 , 2015 ( 2015 - 09 - 13 ) 7.19 While a riot rages outside , a mob sets fire to the store adjoining the barbershop , forcing the Salazars and Manawas to flee . The group reaches Travis ' truck and escapes , but not before Griselda is injured by a collapsing scaffold . Unable to reach a hospital , the group drives to Madison 's house , where Nick , Madison , and Alicia temporarily flee when the zombified Mr. Dawson attempts to enter , attracted by the barking dog Nick had let in . Nick leads Madison and Alicia to the Trans ' house next door , where they take a shotgun . Travis arrives and is attacked by Mr. Dawson , who is shot and killed by Daniel . All three families decide to stay the night and evacuate in the morning . Nurse Liza tends to Griselda 's injured foot but notes that Griselda will die if not treated by a doctor . Ofelia tells Daniel they should flee with Travis , but Daniel insists his family can survive alone and will join his cousin later . The next morning , as the Clarks and Manawas start driving away , the National Guard arrives and quarantines the block . While Travis says , `` It 's going to get better , '' Daniel laments that it 's , `` too late , '' as he watches a guardsman mark the neighboring house . `` Not Fade Away '' Kari Skogland Meaghan Oppenheimer September 20 , 2015 ( 2015 - 09 - 20 ) 6.62 Days after the National Guard quarantines the neighborhood into a Safe Zone , residents try to live normally . Tensions build under the military rule . Madison is stressed by extra work caused by her home 's being overcrowded and Travis ' new role as civilian liaison . Chris shows a video to Travis and Madison of a light signaling from the Dead Zone . Travis talks Doug into getting mental help . Liza medically helps neighbors . Nick steals morphine from Hector via IV drip . Ofelia kisses Adams , who was unable to get Griselda 's medicine . Madison exchanges signals with the flashing light in the Dead Zone . She sneaks outside the fence to investigate and finds evidence that the guardsmen killed civilians , even the uninfected . Travis learns that Doug has been hospitalized for his mental issues . Dr. Exner determines that Liza is not technically a nurse . Daniel warns Madison of his El Salvador experience , when the sick were taken under the guise of receiving hospitalization but instead killed . Soldiers take Griselda and Nick to a hospital , but Nick 's family protests his departure . Liza agrees to go to assist the medical team , despite not wanting to leave her son . Travis retreats to the roof and sees the signal from the Dead Zone . Seconds later , he sees and hears gunfire , followed by darkness . 5 5 `` Cobalt '' Kari Skogland David Wiener September 27 , 2015 ( 2015 - 09 - 27 ) 6.66 In a military cell , Strand bribes a guardsman to save feverish Nick from being moved . Liza helps Dr. Exner with patients at the hospital . Chris is devastated that Liza left voluntarily to help at the hospital , but Travis promises to bring her back . Madison discovers Daniel detaining Adams in the Trans ' basement . Alicia and Chris get drunk in and vandalize the abandoned home of a wealthy family . Strand recruits Nick for an escape plot . Travis convinces Moyers ' squad to take him to the hospital to check on his friends . While en route , Moyers encourages Travis to shoot a zombie , but Travis is emotionally unable to pull the trigger . The soldiers stop to assist another squad in a building infested by zombies , and most of those soldiers , including Moyers , are overcome . The few survivors flee and drop off Travis near the Safe Zone . Travis learns that Daniel tortured Adams into revealing what `` Cobalt '' means : in the morning , all civilians will be killed , and the guardsmen will evacuate the city . Griselda dies of septic shock at the hospital ; Liza shoots her brain to prevent reanimation . Daniel visits a nearby sports arena to verify Adams ' story that it was sealed with 2,000 now - zombified civilians inside . 6 6 `` The Good Man '' Stefan Schwartz Robert Kirkman & Dave Erickson October 4 , 2015 ( 2015 - 10 - 04 ) 6.86 The group drives to the National Guard 's headquarters to rescue Liza , Griselda , and Nick . Adams agrees to be their guide when let go by Travis . The group infiltrates the base after Daniel distracts the guards by leading a horde of walkers from the arena . Travis , Madison , Daniel , and Ofelia go inside , while Alicia and Chris stay behind . Meanwhile , the walkers breach the perimeter defenses and swarm the base . Travis ' group reach the holding cells and set the detainees free before reuniting with Nick , Liza , and Strand . They try to escape through the medical ward , where they discover Dr. Exner has euthanized all of the patients . Dr. Exner tells them of an escape route before presumably committing suicide . Before they can escape , the group encounters Adams , who shoots Ofelia in the arm . Enraged , Travis brutally beats Adams and leaves him for dead . Strand leads the group to his oceanside mansion , where he reveals to Nick that he owns a yacht which he plans to escape on , called the Abigail . On the beach , Liza reveals to Madison that she had been bitten during the escape . Liza pleads with Madison and Travis to euthanize her before she turns . Travis promises to protect Chris before shooting Liza .
  Fact 0.0: The table lists each episode's overall number, season number, title, director, writer, original air date, and U.S. viewers in millions.
  Fact 0.1: Episode 'Pilot' was directed by Adam Davidson and written by Robert Kirkman and Dave Erickson.
  Fact 0.2: Episode 'Pilot' originally aired on August 23, 2015.
  Fact 0.3: Episode 'Pilot' had 10.13 million U.S. viewers.
  Fact 0.4: Nick awakens in a heroin den in an abandoned church, to find his girlfriend Gloria eating a corpse.
  Fact 0.5: While fleeing, Nick is hit by a car and hospitalized.
  Fact 0.6: The doctor tells Madison and Travis that Nick's claims about the incident are heroin hallucinations.
  Fact 0.7: Travis believes Nick after Travis visits the church himself.
  Fact 0.8: Alicia becomes more worried about Nick's chemical dependency.
  Fact 0.9: The next day, school closes early due to high levels of absenteeism and rumors of an epidemic.
  Fact 0.10: Nick escapes from the hospital and meets with Calvin, hoping to learn if the drugs Calvin sold him caused him to hallucinate in the church.
  Fact 0.11: Calvin tries to kill Nick to prevent him from exposing Calvin as a drug dealer or impugning the quality of his drugs.
  Fact 0.12: In the ensuing struggle, Calvin is mortally shot.
  Fact 0.13: After Travis and Madison arrive, the zombified Calvin attacks them.
  Fact 0.14: Nick runs over Calvin repeatedly with Travis's truck.
  Fact 0.15: The three watch in disbelief as the mutilated Calvin is still able to turn his head towards them.
  Fact 0.16: Episode 'So Close, Yet So Far' was directed by Adam Davidson and written by Marco Ramirez.
  Fact 0.17: Episode 'So Close, Yet So Far' originally aired on August 30, 2015.
  Fact 0.18: Episode 'So Close, Yet So Far' had 8.18 million U.S. viewers.
  Fact 0.19: After the run-in with zombified Calvin, Nick, Madison, and Travis choose to flee to the desert.
  Fact 0.20: Nick, Madison, and Travis want Alicia, Liza, and Chris to follow them to the desert.
  Fact 0.21: Alicia finds Matt ill in his disheveled house.
  Fact 0.22: Travis arrives and sees a bite on Matt.
  Fact 0.23: Matt convinces Alicia to leave.
  Fact 0.24: The group returns to Madison's home to gather supplies.
  Fact 0.25: Nick suffers from heroin withdrawal, so Madison drives to her school to get him Oxycodone.
  Fact 0.26: At the school, Madison encounters Tobias scavenging food.
  Fact 0.27: A zombified Artie tries to bite Tobias, so Madison kills Artie and drives Tobias home.
  Fact 0.28: Chris's bus is trapped in a traffic jam caused by a zombie shooting by the police.
  Fact 0.29: Chris films the event and joins in a protest against that and other recent fatal police shootings, when Travis and Liza meet up with him.
  Fact 0.30: A riot erupts after police shoot down another zombie.
  Fact 0.31: The three Manawas find refuge with the Salazars in their gated barbershop-home.
  Fact 0.32: Travis tells Madison to take the kids to the desert without him, and he will catch up.
  Fact 0.33: Alicia witnesses her zombified neighbor, Mr. Dawson, attacking Mrs. Cruz across the street.
  Fact 0.34: Madison prevents Alicia from intervening.
  Fact 0.35: The group inside the barbershop remains trapped, while the riot outside intensifies.
  Fact 0.36: Episode 'The Dog' was directed by Adam Davidson and written by Jack LoGiudice.
  Fact 0.37: Episode 'The Dog' originally aired on September 13, 2015.
  Fact 0.38: Episode 'The Dog' had 7.19 million U.S. viewers.
  Fact 0.39: While a riot rages outside, a mob sets fire to the store adjoining the barbershop, forcing the Salazars and Manawas to flee.
  Fact 0.40: The group reaches Travis's truck and escapes, but not before Griselda is injured by a collapsing scaffold.
  Fact 0.41: Unable to reach a hospital, the group drives to Madison's house.
  Fact 0.42: Nick, Madison, and Alicia temporarily flee when the zombified Mr. Dawson attempts to enter.
  Fact 0.43: Mr. Dawson is attracted by the barking dog Nick had let in.
  Fact 0.44: Nick leads Madison and Alicia to the Trans' house next door, where they take a shotgun.
  Fact 0.45: Travis arrives and is attacked by Mr. Dawson.
  Fact 0.46: Mr. Dawson is shot and killed by Daniel.
  Fact 0.47: All three families decide to stay the night and evacuate in the morning.
  Fact 0.48: Nurse Liza tends to Griselda's injured foot but notes that Griselda will die if not treated by a doctor.
  Fact 0.49: Ofelia tells Daniel they should flee with Travis.
  Fact 0.50: Daniel insists his family can survive alone and will join his cousin later.
  Fact 0.51: The next morning, as the Clarks and Manawas start driving away, the National Guard arrives and quarantines the block.
  Fact 0.52: Travis says 'It's going to get better.'
  Fact 0.53: Daniel laments that it's 'too late' as he watches a guardsman mark the neighboring house.
  Fact 0.54: Episode 'Not Fade Away' was directed by Kari Skogland and written by Meaghan Oppenheimer.
  Fact 0.55: Episode 'Not Fade Away' originally aired on September 20, 2015.
  Fact 0.56: Episode 'Not Fade Away' had 6.62 million U.S. viewers.
  Fact 0.57: Days after the National Guard quarantines the neighborhood into a Safe Zone, residents try to live normally.
  Fact 0.58: Tensions build under the military rule.
  Fact 0.59: Madison is stressed by extra work caused by her home's being overcrowded.
  Fact 0.60: Madison is stressed by Travis's new role as civilian liaison.
  Fact 0.61: Chris shows a video to Travis and Madison of a light signaling from the Dead Zone.
  Fact 0.62: Travis talks Doug into getting mental help.
  Fact 0.63: Liza medically helps neighbors.
  Fact 0.64: Nick steals morphine from Hector via IV drip.
  Fact 0.65: Ofelia kisses Adams, who was unable to get Griselda's medicine.
  Fact 0.66: Madison exchanges signals with the flashing light in the Dead Zone.
  Fact 0.67: Madison sneaks outside the fence to investigate.
  Fact 0.68: Madison finds evidence that the guardsmen killed civilians, even the uninfected.
  Fact 0.69: Travis learns that Doug has been hospitalized for his mental issues.
  Fact 0.70: Dr. Exner determines that Liza is not technically a nurse.
  Fact 0.71: Daniel warns Madison of his El Salvador experience, when the sick were taken under the guise of receiving hospitalization but instead killed.
  Fact 0.72: Soldiers take Griselda and Nick to a hospital, but Nick's family protests his departure.
  Fact 0.73: Liza agrees to go to assist the medical team, despite not wanting to leave her son.
  Fact 0.74: Travis retreats to the roof and sees the signal from the Dead Zone.
  Fact 0.75: Seconds later, Travis sees and hears gunfire, followed by darkness.
  Fact 0.76: Episode 'Cobalt' is overall number 5 and season number 5.
  Fact 0.77: Episode 'Cobalt' was directed by Kari Skogland and written by David Wiener.
  Fact 0.78: Episode 'Cobalt' originally aired on September 27, 2015.
  Fact 0.79: Episode 'Cobalt' had 6.66 million U.S. viewers.
  Fact 0.80: In a military cell, Strand bribes a guardsman to save feverish Nick from being moved.
  Fact 0.81: Liza helps Dr. Exner with patients at the hospital.
  Fact 0.82: Chris is devastated that Liza left voluntarily to help at the hospital.
  Fact 0.83: Travis promises to bring Liza back.
  Fact 0.84: Madison discovers Daniel detaining Adams in the Trans' basement.
  Fact 0.85: Alicia and Chris get drunk in and vandalize the abandoned home of a wealthy family.
  Fact 0.86: Strand recruits Nick for an escape plot.
  Fact 0.87: Travis convinces Moyers' squad to take him to the hospital to check on his friends.
  Fact 0.88: While en route, Moyers encourages Travis to shoot a zombie.
  Fact 0.89: Travis is emotionally unable to pull the trigger.
  Fact 0.90: The soldiers stop to assist another squad in a building infested by zombies.
  Fact 0.91: Most of those soldiers, including Moyers, are overcome.
  Fact 0.92: The few survivors flee and drop off Travis near the Safe Zone.
  Fact 0.93: Travis learns that Daniel tortured Adams into revealing what 'Cobalt' means.
  Fact 0.94: 'Cobalt' means that in the morning, all civilians will be killed, and the guardsmen will evacuate the city.
  Fact 0.95: Griselda dies of septic shock at the hospital.
  Fact 0.96: Liza shoots Griselda's brain to prevent reanimation.
  Fact 0.97: Daniel visits a nearby sports arena to verify Adams' story that it was sealed with 2,000 now-zombified civilians inside.
  Fact 0.98: Episode 'The Good Man' is overall number 6 and season number 6.
  Fact 0.99: Episode 'The Good Man' was directed by Stefan Schwartz and written by Robert Kirkman and Dave Erickson.
  Fact 0.100: Episode 'The Good Man' originally aired on October 4, 2015.
  Fact 0.101: Episode 'The Good Man' had 6.86 million U.S. viewers.
  Fact 0.102: The group drives to the National Guard's headquarters to rescue Liza, Griselda, and Nick.
  Fact 0.103: Adams agrees to be their guide when let go by Travis.
  Fact 0.104: The group infiltrates the base after Daniel distracts the guards by leading a horde of walkers from the arena.
  Fact 0.105: Travis, Madison, Daniel, and Ofelia go inside, while Alicia and Chris stay behind.
  Fact 0.106: Meanwhile, the walkers breach the perimeter defenses and swarm the base.
  Fact 0.107: Travis's group reaches the holding cells and sets the detainees free.
  Fact 0.108: Travis's group reunites with Nick, Liza, and Strand before trying to escape.
  Fact 0.109: The group tries to escape through the medical ward.
  Fact 0.110: The group discovers Dr. Exner has euthanized all of the patients in the medical ward.
  Fact 0.111: Dr. Exner tells them of an escape route before presumably committing suicide.
  Fact 0.112: Before they can escape, the group encounters Adams, who shoots Ofelia in the arm.
  Fact 0.113: Enraged, Travis brutally beats Adams and leaves him for dead.
  Fact 0.114: Strand leads the group to his oceanside mansion.
  Fact 0.115: At the mansion, Strand reveals to Nick that he owns a yacht which he plans to escape on, called the Abigail.
  Fact 0.116: On the beach, Liza reveals to Madison that she had been bitten during the escape.
  Fact 0.117: Liza pleads with Madison and Travis to euthanize her before she turns.
  Fact 0.118: Travis promises to protect Chris before shooting Liza.

Retrieved items:
<item 1>
Fear the Walking Dead (season 1)
296 - ' Fear the Walking Dead ' and more '' . HitFix . Retrieved August 22 , 2015 . Jump up ^ Sepinwall , Alan ( August 20 , 2015 ) . `` Review : ' Fear the
Walking Dead ' goes back to the dawn of the zombie apocalypse '' . HitFix . Retrieved August 22 , 2015 . Jump up ^ Hibberd , James ( August 24 , 2015 ) . ``
Fear the Walking Dead premiere makes cable ratings history '' . Entertainment Weekly . Retrieved August 24 , 2015 . Jump up ^ Patten , Dominic ( August 24 ,
2015 ) . `` ' Fear The Walking Dead ' Debut Ratings Draw 10.1 M Viewers , Shatters Cable Records '' . Deadline.com . Retrieved August 24 , 2015 . Jump up ^
Kissell , Rick . `` ' Fear the Walking Dead ' Premiere Powers AMC Global to Record Ratings '' . Variety . Retrieved August 28 , 2015 .
</item 1>

<item 2>
Fear the Walking Dead (season 1)
Supporting cast ( edit ) Patricia Reyes Spíndola as Griselda Salazar : Ofelia 's mother , who emigrated from El Salvador with her husband Daniel to escape
political unrest . Scott Lawrence as Artie Costa , the principal at the high school where Madison and Travis work . Lincoln A. Castellanos as Tobias : A wise -
beyond - his - years high school senior . Maestro Harrell as Matt : Alicia 's boyfriend . Shawn Hatosy as Cpl . Andrew Adams : A well - intentioned military man
with a soulful disposition , who is out of his element . Jamie McShane as Lt. Moyers : The leader of the National Guard contingent in charge of protecting
Madison 's neighborhood . He does not take the complaints of the citizens too seriously and is a loose cannon . Sandrine Holt as Dr. Bethany Exner : A confident
and skilled doctor . Colman Domingo as Victor Strand : A smart and sophisticated businessman with a mysterious past . Episodes ( edit ) See also : List of Fear
the Walking Dead episodes No . overall No.
</item 2>

<item 3>
Fear the Walking Dead (season 1)
The site 's critical consensus reads , `` Fear the Walking Dead recycles elements of its predecessor , but it 's still moody and engrossing enough to compete
with the original . '' On Metacritic , the season has a score of 66 out of 100 , based on 33 critics , indicating `` generally favorable reviews '' . Elisabeth
Vincentelli of the New York Post rated the first two episodes three out of four stars , stating that `` ( They ) are creepily suspenseful -- they 're great
examples of how effective a slow pace and a moody atmosphere can be . '' Another positive review of the first episode came from Ken Tucker of Yahoo TV , who
wrote , `` Fear the Walking Dead is a mood piece , more artful than the original series '' and that the cast is `` terrific '' . Tim Goodman of The Hollywood
Reporter gave an average review , writing , `` The 90 - minute first episode and the hour - long second episode are , while not actually boring , certainly less
magnetic than the original . ''
</item 3>

<item 4>
Fear the Walking Dead (season 1)
overall No. in season Title Directed by Written by Original air date U.S. viewers ( millions ) `` Pilot '' Adam Davidson Robert Kirkman & Dave Erickson August
23 , 2015 ( 2015 - 08 - 23 ) 10.13 Nick awakens in a heroin den in an abandoned church , to find his girlfriend Gloria eating a corpse . While fleeing , he is
hit by a car and hospitalized . The doctor tells Madison and Travis that Nick 's claims about the incident are heroin hallucinations , but Travis believes Nick
after visiting the church himself . Alicia becomes more worried about Nick 's chemical dependency . The next day , school closes early due to the high levels of
absenteeism and rumors of an epidemic . Nick escapes from the hospital and meets with Calvin , hoping to learn if the drugs Calvin sold him caused him to
hallucinate in the church . Calvin tries to kill Nick to prevent him from exposing Calvin as a drug dealer or impugning the quality of his drugs . In the
ensuing struggle , Calvin is mortally shot . After Travis and Madison arrive , the zombified Calvin attacks them .
</item 4>

<item 5>
Fear the Walking Dead (season 1)
Unable to reach a hospital , the group drives to Madison 's house , where Nick , Madison , and Alicia temporarily flee when the zombified Mr. Dawson attempts to
enter , attracted by the barking dog Nick had let in . Nick leads Madison and Alicia to the Trans ' house next door , where they take a shotgun . Travis arrives
and is attacked by Mr. Dawson , who is shot and killed by Daniel . All three families decide to stay the night and evacuate in the morning . Nurse Liza tends to
Griselda 's injured foot but notes that Griselda will die if not treated by a doctor . Ofelia tells Daniel they should flee with Travis , but Daniel insists his
family can survive alone and will join his cousin later . The next morning , as the Clarks and Manawas start driving away , the National Guard arrives and
quarantines the block . While Travis says , `` It 's going to get better , '' Daniel laments that it 's , `` too late , '' as he watches a guardsman mark the
neighboring house .
</item 5>

<item 6>
Fear the Walking Dead (season 1)
TV by the Numbers . October 2 , 2015 . Retrieved March 27 , 2018 . Jump up ^ Lambert , David ( October 6 , 2015 ) . `` Fear the Walking Dead - Press Release
Announces ' The Complete 1st Season ' on Blu - ray , DVD '' . TVShowsOnDVD.com . Retrieved October 6 , 2015 . Jump up ^ Lambert , David ( January 20 , 2016 ) .
`` Fear the Walking Dead - ' The Complete 1st Season : Special Edition 's ' Press Release ! '' . TVShowsOnDVD.com . Retrieved January 21 , 2016 . External links
( edit ) Official website List of Fear the Walking Dead episodes on IMDb ( hide ) The Walking Dead Robert Kirkman Tony Moore Charlie Adlard Comic books The
Walking Dead Television series The Walking Dead Episodes season 1 5 6 7 8 Accolades Soundtrack Vol.
</item 6>

<item 7>
Fear the Walking Dead (season 1)
Dr. Exner determines that Liza is not technically a nurse . Daniel warns Madison of his El Salvador experience , when the sick were taken under the guise of
receiving hospitalization but instead killed . Soldiers take Griselda and Nick to a hospital , but Nick 's family protests his departure . Liza agrees to go to
assist the medical team , despite not wanting to leave her son . Travis retreats to the roof and sees the signal from the Dead Zone . Seconds later , he sees
and hears gunfire , followed by darkness . 5 5 `` Cobalt '' Kari Skogland David Wiener September 27 , 2015 ( 2015 - 09 - 27 ) 6.66 In a military cell , Strand
bribes a guardsman to save feverish Nick from being moved . Liza helps Dr. Exner with patients at the hospital . Chris is devastated that Liza left voluntarily
to help at the hospital , but Travis promises to bring her back . Madison discovers Daniel detaining Adams in the Trans ' basement . Alicia and Chris get drunk
in and vandalize the abandoned home of a wealthy family .
</item 7>

<item 8>
Fear the Walking Dead (season 1)
1 Talking Dead Fear the Walking Dead Episodes season 1 Web series The Walking Dead Torn Apart Cold Storage Fear the Walking Dead Flight 462 Miscellaneous Video
games Season One `` 400 Days '' Two Michonne Three : A New Frontier Other games Survival Instinct Road to Survival Rides The Walking Dead : The Ride Novels Rise
of the Governor The Road to Woodbury The Fall of the Governor Descent Invasion Search and Destroy Return to Woodbury Characters Lists Comic book series
Television series Aaron Alden Amy Jessie Anderson Andrea Axel Tara Chambler Clementine Daryl Dixon Merle Dixon Dwight Rosita Espinosa Lee Everett King Ezekiel
Abraham Ford Gareth The Governor Gregory Beth Greene Hershel Greene Maggie Greene Carl Grimes Lori Grimes Rick Grimes Dale Horvath Jadis Morgan Jones Lilly
Milton Mamet Caesar Martinez Deanna Monroe Paul `` Jesus '' Monroe Spencer Monroe Morales Michonne Negan Olivia The Prisoners Carol Peletier Sophia Peletier
Eugene Porter Glenn Rhee Lizzie and Mika Samuels Simon Gabriel Stokes Bob Stookey T - Dog Shane Walsh Sasha Williams Tyreese Williams Retrieved from ``
https://en.wikipedia.org/w/index.
</item 8>

<item 9>
Fear the Walking Dead (season 1)
Chris ' bus is trapped in a traffic jam caused by a zombie shooting by the police . He films the event and joins in a protest against that and other recent
fatal police shootings , when Travis and Liza meet up with him . A riot erupts after police shoot down another zombie , but the three Manawas find refuge with
the Salazars in their gated barbershop - home . Travis tells Madison to take the kids to the desert without him ; he will catch up . Alicia witnesses her
zombified neighbor , Mr. Dawson , attacking Mrs. Cruz across the street , but Madison prevents her from intervening . The group inside the barbershop remains
trapped , while the riot outside intensifies . `` The Dog '' Adam Davidson Jack LoGiudice September 13 , 2015 ( 2015 - 09 - 13 ) 7.19 While a riot rages outside
, a mob sets fire to the store adjoining the barbershop , forcing the Salazars and Manawas to flee . The group reaches Travis ' truck and escapes , but not
before Griselda is injured by a collapsing scaffold .
</item 9>

<item 10>
Fear the Walking Dead (season 1)
Alicia and Chris get drunk in and vandalize the abandoned home of a wealthy family . Strand recruits Nick for an escape plot . Travis convinces Moyers ' squad
to take him to the hospital to check on his friends . While en route , Moyers encourages Travis to shoot a zombie , but Travis is emotionally unable to pull the
trigger . The soldiers stop to assist another squad in a building infested by zombies , and most of those soldiers , including Moyers , are overcome . The few
survivors flee and drop off Travis near the Safe Zone . Travis learns that Daniel tortured Adams into revealing what `` Cobalt '' means : in the morning , all
civilians will be killed , and the guardsmen will evacuate the city . Griselda dies of septic shock at the hospital ; Liza shoots her brain to prevent
reanimation . Daniel visits a nearby sports arena to verify Adams ' story that it was sealed with 2,000 now - zombified civilians inside .
</item 10>

<item 11>
The Walking Dead (comic book)
, Suite A , Orange , CA 92867 : Image Comics External links ( edit ) Official website ( hide ) The Walking Dead Robert Kirkman Tony Moore Charlie Adlard Comic
books The Walking Dead Television series The Walking Dead Episodes season 1 5 6 7 8 Accolades Soundtrack Vol. 1 Talking Dead Fear the Walking Dead Episodes
season 1 Web series The Walking Dead Torn Apart Cold Storage Fear the Walking Dead Flight 462 Miscellaneous Video games Season One `` 400 Days '' Two Michonne
Three : A New Frontier Other games Survival Instinct Road to Survival Rides The Walking Dead : The Ride Novels Rise of the Governor The Road to Woodbury The
Fall of the Governor Descent Invasion Search and Destroy Return to Woodbury Characters Lists Comic book series Television series Aaron Alden Amy Jessie Anderson
Andrea Axel Tara Chambler Clementine Daryl Dixon Merle Dixon Dwight Rosita Espinosa Lee Everett King Ezekiel Abraham Ford Gareth The Governor Gregory Beth
Greene Hershel Greene Maggie Greene Carl Grimes Lori Grimes Rick Grimes Dale Horvath Jadis Morgan Jones Lilly Milton Mamet Caesar Martinez Deanna Monroe Paul ``
Jesus '' Monroe Spencer Monroe Morales Michonne Negan Olivia The Prisoners Carol
</item 11>

<item 12>
Fear the Walking Dead (season 1)
Variety . Retrieved August 12 , 2015 . Jump up ^ Patten , Dominic ( July 31 , 2015 ) . `` ' Fear The Walking Dead ' Producer Teases Link To ' Walking Dead ' As
Season 2 Episode Order Set -- TCA '' . Deadline.com . Retrieved August 1 , 2015 . Jump up ^ Ausiello , Michael ( March 9 , 2015 ) . `` AMC 's Walking Dead
Spinoff Snags Two - Season Order , Premiere Date '' . TVLine . Retrieved March 9 , 2015 . ^ Jump up to : Kondolojy , Amanda ( August 25 , 2015 ) . `` Sunday
Cable Ratings : ' Fear the Walking Dead ' Tops Night + ' Talking Dead ' , ' Naked & Afraid ' , ' Rick & Morty ' , & More '' . TV by the Numbers . Retrieved
August 25 , 2015 . ^ Jump up to : Bibel , Sara ( September 1 , 2015 ) .
</item 12>

<item 13>
Fear the Walking Dead (season 1)
6 6 `` The Good Man '' Stefan Schwartz Robert Kirkman & Dave Erickson October 4 , 2015 ( 2015 - 10 - 04 ) 6.86 The group drives to the National Guard 's
headquarters to rescue Liza , Griselda , and Nick . Adams agrees to be their guide when let go by Travis . The group infiltrates the base after Daniel distracts
the guards by leading a horde of walkers from the arena . Travis , Madison , Daniel , and Ofelia go inside , while Alicia and Chris stay behind . Meanwhile ,
the walkers breach the perimeter defenses and swarm the base . Travis ' group reach the holding cells and set the detainees free before reuniting with Nick ,
Liza , and Strand . They try to escape through the medical ward , where they discover Dr. Exner has euthanized all of the patients . Dr. Exner tells them of an
escape route before presumably committing suicide . Before they can escape , the group encounters Adams , who shoots Ofelia in the arm . Enraged , Travis
brutally beats Adams and leaves him for dead .
</item 13>

<item 14>
Fear the Walking Dead (season 1)
After Travis and Madison arrive , the zombified Calvin attacks them . Nick runs over Calvin repeatedly with Travis ' truck , and the three watch in disbelief as
the mutilated Calvin is still able to turn his head towards them . `` So Close , Yet So Far '' Adam Davidson Marco Ramirez August 30 , 2015 ( 2015 - 08 - 30 )
8.18 After the run - in with zombified Calvin , Nick , Madison , and Travis choose to flee to the desert , and they want Alicia , Liza , and Chris to follow .
Alicia finds Matt ill in his disheveled house . Travis arrives and sees a bite on Matt , who convinces Alicia to leave . The group returns to Madison 's home to
gather supplies . Nick suffers from heroin withdrawal , so Madison drives to her school to get him Oxycodone . There , she encounters Tobias scavenging food . A
zombified Artie tries to bite Tobias , so Madison kills Artie and drives Tobias home . Chris ' bus is trapped in a traffic jam caused by a zombie shooting by
the police .
</item 14>

<item 15>
Fear the Walking Dead (season 1)
On March 9 , 2015 , AMC announced it had ordered Fear the Walking Dead to series , with a two - season commitment . The second season , comprising 15 episodes ,
premiered on April 10 , 2016 . The season follows a dysfunctional , blended family composed of high school guidance counselor Madison Clark , her English
teacher fiancé Travis Manawa , her daughter Alicia , her drug - addicted son Nick , Travis ' son from a previous marriage , Chris , Chris ' mother Liza Ortiz ,
and others who join their group at the onset of the zombie apocalypse . Contents ( hide ) 1 Cast 1.1 Main cast 1.2 Supporting cast 2 Episodes 3 Production 3.1
Development 3.2 Casting 3.3 Filming 4 Reception 4.1 Critical response 4.2 Ratings 5 Home media releases 6 References 7 External links Cast ( edit ) Main cast (
edit ) Kim Dickens as Madison Clark : A high school guidance counselor , Travis ' girlfriend , Alicia and Nick 's mother , and Chris ' stepmother .
</item 15>

<item 16>
Fear the Walking Dead (season 1)
Fear the Walking Dead ( season 1 ) - wikipedia Fear the Walking Dead ( season 1 ) Jump to : navigation , search Fear the Walking Dead ( season 1 ) Home media
cover art Starring Kim Dickens Cliff Curtis Frank Dillane Alycia Debnam - Carey Elizabeth Rodriguez Mercedes Mason Lorenzo James Henrie Rubén Blades Country of
origin United States No. of episodes 6 Release Original network AMC Original release August 23 ( 2015 - 08 - 23 ) -- October 4 , 2015 ( 2015 - 10 - 04 ) Season
chronology Next → Season 2 List of Fear the Walking Dead episodes The first season of Fear the Walking Dead , an American horror - drama television series on
AMC , premiered on August 23 , 2015 , and concluded on October 4 , 2015 , consisting of six episodes . The series is a companion series and prequel to The
Walking Dead , which is based on the comic book series of the same name by Robert Kirkman , Tony Moore , and Charlie Adlard .
</item 16>

<item 17>
Fear the Walking Dead (season 1)
Enraged , Travis brutally beats Adams and leaves him for dead . Strand leads the group to his oceanside mansion , where he reveals to Nick that he owns a yacht
which he plans to escape on , called the Abigail . On the beach , Liza reveals to Madison that she had been bitten during the escape . Liza pleads with Madison
and Travis to euthanize her before she turns . Travis promises to protect Chris before shooting Liza . Production ( edit ) Development ( edit ) In September
2013 , AMC announced they were developing a companion series to The Walking Dead , which follows a different set of characters created by Robert Kirkman . In
September 2014 , AMC ordered a pilot , which was written by Kirkman and Dave Erickson , and directed by Adam Davidson , and is executive produced by Kirkman ,
Erickson , Gale Anne Hurd , and David Alpert , with Erickson serving as showrunner . The project was originally known as Cobalt .
</item 17>

<item 18>
Fear the Walking Dead (season 1)
Rotten Tomatoes . Retrieved August 25 , 2015 . Jump up ^ `` Fear the Walking Dead : Season 1 '' . Metacritic . Retrieved August 25 , 2015 . Jump up ^
Vincentelli , Elisabeth ( August 20 , 2015 ) . `` ' Walking Dead ' prequel is creepily suspenseful '' . New York Post . Retrieved August 20 , 2015 . Jump up ^
Tucker , Ken ( August 5 , 2015 ) . `` ' Fear the Walking Dead ' : Artful Suspense , Not Bloody Horror '' . Yahoo TV . Retrieved August 20 , 2015 . Jump up ^
Goodman , Tim ( August 4 , 2015 ) . `` ' Fear the Walking Dead ' : TV Review '' . The Hollywood Reporter . Retrieved August 20 , 2015 . Jump up ^ Fienberg ,
Daniel ( August 20 , 2015 ) . `` No. 296 - ' Fear the Walking Dead ' and more '' . HitFix .
</item 18>

<item 19>
Fear the Walking Dead (season 1)
The project was originally known as Cobalt . Casting ( edit ) In December 2014 , the first four starring roles were cast : Kim Dickens as Madison , the female
lead ; Cliff Curtis as Travis Manawa , the male lead ; Frank Dillane as Nick ; and Alycia Debnam - Carey as Alicia . In April and May , 2015 , Elizabeth
Rodriguez and Mercedes Mason were announced as series regulars , both in unknown roles . Filming ( edit ) Production of the pilot episode began in early 2015
and ended on February 6 , 2015 . The pilot episode was filmed in Los Angeles ; the remaining first - season episodes were filmed in Vancouver , British Columbia
, Canada . Production on the remaining five first - season episodes began on May 11 , 2015 . Adam Davidson , who directed the pilot , also directed the series '
second and third episodes . Reception ( edit ) Critical response ( edit ) On Rotten Tomatoes , the season has a rating of 77 % , based on 57 reviews , whose
average rating is 6.7 / 10 .
</item 19>

<item 20>
Fear the Walking Dead (season 1)
`` Not Fade Away '' Kari Skogland Meaghan Oppenheimer September 20 , 2015 ( 2015 - 09 - 20 ) 6.62 Days after the National Guard quarantines the neighborhood
into a Safe Zone , residents try to live normally . Tensions build under the military rule . Madison is stressed by extra work caused by her home 's being
overcrowded and Travis ' new role as civilian liaison . Chris shows a video to Travis and Madison of a light signaling from the Dead Zone . Travis talks Doug
into getting mental help . Liza medically helps neighbors . Nick steals morphine from Hector via IV drip . Ofelia kisses Adams , who was unable to get Griselda
's medicine . Madison exchanges signals with the flashing light in the Dead Zone . She sneaks outside the fence to investigate and finds evidence that the
guardsmen killed civilians , even the uninfected . Travis learns that Doug has been hospitalized for his mental issues . Dr. Exner determines that Liza is not
technically a nurse .
</item 20>
=== END ITEM id=022c9e5ffc2301c9 ===

=== ITEM id=d99ce3daf014f74a ===
Gold sentences and facts:
Sentence 0: San Antonio International Airport (IATA: SAT, ICAO: KSAT, FAA LID: SAT) is an international airport located in San Antonio, Texas and serving the Greater San Antonio metropolitan area.
  Fact 0.0: San Antonio International Airport has the IATA code SAT.
  Fact 0.1: San Antonio International Airport has the ICAO code KSAT.
  Fact 0.2: San Antonio International Airport has the FAA LID SAT.
  Fact 0.3: San Antonio International Airport is an international airport.
  Fact 0.4: San Antonio International Airport is located in San Antonio, Texas.
  Fact 0.5: San Antonio International Airport serves the Greater San Antonio metropolitan area.
Sentence 1: Yakutat Airport (IATA: YAK, ICAO: PAYA, FAA LID: YAK) is a state owned, public use airport located three nautical miles (6 km) southeast of the central business district of Yakutat, a city and borough in the U.S. state of Alaska which has no road access to the outside world.
  Fact 1.0: Yakutat Airport has the IATA code YAK.
  Fact 1.1: Yakutat Airport has the ICAO code PAYA.
  Fact 1.2: Yakutat Airport has the FAA LID YAK.
  Fact 1.3: Yakutat Airport is a state owned, public use airport.
  Fact 1.4: Yakutat Airport is located three nautical miles (6 km) southeast of the central business district of Yakutat.
  Fact 1.5: Yakutat is a city and borough in the U.S. state of Alaska.
  Fact 1.6: Yakutat has no road access to the outside world.

Retrieved items:
<item 1>
San Antonio International
San Antonio International was an American soccer club based in San Antonio, Texas that was a member of the Lone Star Soccer Alliance.
</item 1>

<item 2>
Texarkana Regional Airport
Texarkana Regional Airport (IATA: TXK, ICAO: KTXK, FAA LID: TXK) , also known as Webb Field, is a public use airport located three nautical miles (6 km)
northeast of the central business district of Texarkana, a city in Miller County, Arkansas, United States.

 It is owned by the Texarkana Airport Authority.

 The airport is located within the city limits of Texarkana, roughly 3 miles east of State Line Avenue.

 The front gate opens to the northwest, at the intersection of Arkansas Boulevard and U.S. Route 67.

 A Union Pacific Railroad line runs parallel to US 67 on the side of the highway facing the airport.

 It is mostly used for general aviation, but is also served by American Eagle.
</item 2>

<item 3>
M7 Aerospace
M7 Aerospace LP is an aerospace company with its headquarters on the property of San Antonio International Airport in Uptown San Antonio, Texas, United States.
</item 3>

<item 4>
Trinity University (Texas)
Trinity University is a private liberal arts college in San Antonio, Texas.

 Founded in 1869, its campus is located in the Monte Vista Historic District adjacent to Brackenridge Park.

 The campus is three miles north of downtown San Antonio and the River Walk and six miles south of the San Antonio International Airport.

 The student body consists of approximately 2,300 undergraduate and 200 graduate students.

 Trinity offers 42 majors and 57 minors among 6 degree programs and has an endowment of $1.1 billion, the 85th largest in the country, which permits it to
provide resources typically associated with much larger colleges and universities.
</item 4>

<item 5>
Yakutat Airport
Yakutat Airport (IATA: YAK, ICAO: PAYA, FAA LID: YAK) is a state owned, public use airport located three nautical miles (6 km) southeast of the central business
district of Yakutat, a city and borough in the U.S. state of Alaska which has no road access to the outside world.

 Airline service is subsidized by the Essential Air Service program.
</item 5>

<item 6>
Ta'if Regional Airport
Ta'if Regional Airport (IATA: TIF, ICAO: OETF) is an airport in Ta'if, Saudi Arabia.

 Despite its name, it also offers many international flights as well.

 The airport is located 30 km to the east of Taif and 70 km from Mecca.

 The airport is considered important in Saudi aviation history as it witnessed the first landing of Ibn Saud's plane, founder of the Kingdom.

 It was converted to a regional airport in 2009 when GACA allowed international airlines to operate at the airport as the city's population was increasing and
to reduce pressure on the three main airports at the time.

 Despite being named as a "Regional" airport, the airport actually has international flights destinations in half a dozen countries outside of Saudi Arabia.
</item 6>

<item 7>
San Antonio International Airport
San Antonio International Airport (IATA: SAT, ICAO: KSAT, FAA LID: SAT) is an international airport located in San Antonio, Texas and serving the Greater San
Antonio metropolitan area.

 It is located in Uptown Central San Antonio, about 8 miles north of Downtown.

 Its has three runways and covers 2,305 acres (933 ha).

 Its elevation is 809 ft above sea level.

 SAT is a Class C airport.
</item 7>

<item 8>
San Antonio Crowne Plaza
The San Antonio Crowne Plaza is a 10 story hotel near the San Antonio Airport San Antonio, Texas, USA.

 Located 2.6 miles from the San Antonio International Airport, this contemporary hotel is also 7 miles from the San Antonio River Walk and 10 miles from the
Alamo.
</item 8>

<item 9>
Gates of the Arctic National Park and Preserve
Gates of the Arctic National Park and Preserve is a U.S. National Park in Alaska.

 It is the northernmost national park in the U.S. (the entirety of the park lies north of the Arctic Circle) and the second largest at 8,472,506 acres ,
slightly larger in area than Belgium.

 The park consists primarily of portions of the Brooks Range of mountains.

 It was first protected as a U.S. National Monument on December 1, 1978, before becoming a national park and preserve two years later in 1980 upon passage of
the Alaska National Interest Lands Conservation Act.

 A large part of the park is protected in the Gates of the Arctic Wilderness which covers 7,167,192 acre .

 The wilderness area adjoins the Noatak Wilderness Area and together they form the largest contiguous wilderness in the United States.
</item 9>

<item 10>
Albany International Airport
Albany International Airport (IATA: ALB, ICAO: KALB, FAA LID: ALB) is a public airport seven miles (11 km) northwest of Albany, in Albany County, New York,
United States.

 It is owned by the Albany County Airport Authority.
</item 10>

<item 11>
Salt Lake City International Airport
Salt Lake City International Airport (IATA: SLC, ICAO: KSLC, FAA LID: SLC) is a civil-military airport located about 4 miles west of Downtown Salt Lake City,
Utah in the United States.

 The airport is the closest commercial airport for more than 2.5 million people and is within a 30-minute drive of nearly 1.3 million jobs.
</item 11>

<item 12>
Hoonah Airport
Hoonah Airport (IATA: HNH, ICAO: PAOH, FAA LID: HNH) is a state-owned public-use airport located one nautical mile (2 km) southeast of the central business
district of Hoonah, Alaska.
</item 12>

<item 13>
Alutiiq Museum
The Alutiiq Museum or Alutiiq Museum and Archaeological Repository is a non-profit museum and cultural center dedicated to preserving and sharing the cultural
traditions of the Koniag Alutiiq branch of Sugpiaq ~ Alutiiq of the Alaska Native people.

 The museum is a state-of-the-art facility and is located on the first floor of the "Alutiiq Center" of Kodiak, Alaska.

 Alutiiq Museum is one of three museums in Kodiak.

 The museum is the seventh museum in Alaska and the second "tribal museum" in the United States to be accredited.

 The museum provides tours of its exhibits, laboratory and collections storage facilities to educational groups.

 The museum will accept materials relevant to the prehistoric, historic, and contemporary cultural history of the Native peoples who settled the Koniag Alutiiq
Nation.

 Such materials include, but are not limited to, archaeological, ethnological, photographic, film, audio, archival, and natural history specimens.
</item 13>

<item 14>
Stepanakert Airport
Stepanakert Airport (Armenian: Ստեփանակերտի Օդանավակայան ), is an airport in Khojaly, near Stepanakert, the capital city of the "de facto" independent Republic
of Artsakh (NKR) which is an internationally recognized part of Azerbaijan.

 The airport has been under the control of the Republic of Artsakh since 1992.

 Flights ceased to take place with the escalation of the Nagorno-Karabakh War in 1990.

 As the airport lies within the internationally recognized borders of Azerbaijan, and the current government is unrecognized, there are no codes for the airport
in the official IATA list.
</item 14>

<item 15>
Pago Pago International Airport
Pago Pago International Airport (IATA: PPG, ICAO: NSTU, FAA LID: PPG) , also known as Tafuna Airport, is a public airport located 7 miles (11.3 km) southwest of
the central business district of Pago Pago, in the village and plains of Tafuna on the island of Tutuila in American Samoa, an unincorporated territory of the
United States.
</item 15>

<item 16>
SyberJet Aircraft
SyberJet Aircraft is the manufacturer of the SJ30 light business jet.

 The company's headquarters is in Cedar City, Utah adjacent to the Cedar City Regional Airport with additional engineering offices and manufacturing, service,
repair and fatigue test facilities near and on the San Antonio International Airport in San Antonio, Texas.
</item 16>

<item 17>
Sharp County Regional Airport
Sharp County Regional Airport (IATA: CKK, ICAO: KCVK, FAA LID: CVK) is a public-use airport in Sharp County, Arkansas, United States.

 It is located three nautical miles (4 mi, 6 km) northeast of the central business district of Ash Flat, Arkansas.

 The airport is owned by the Sharp County Regional Airport Authority.
</item 17>

<item 18>
Robert B. Atwood Building
The Robert B. Atwood Building is an office building located at 550 West 7th Avenue in Downtown Anchorage, Alaska.

 The building houses government offices for the State of Alaska.

 Standing at 20 stories and 81 m (265 ft), it is the second-tallest building in Alaska.

 The building was formerly known as the "Bank of America Center".

 Together with the slightly taller Conoco-Phillips Building, the skyscraper defines Anchorage's skyline.
</item 18>

<item 19>
Kunming Changshui International Airport
Kunming Changshui International Airport (IATA: KMG, ICAO: ZPPP) is the primary airport serving Kunming, the capital of Yunnan Province, China.

 The airport is located 24.5 km northeast of the city center in a graded mountainous area about 2100 m above sea level.

 The airport opened at 08:00 (UTC+8) on June 28, 2012, replacing the old Kunming Wujiaba International Airport, which will be demolished.

 As a gateway to Southeast and South Asia, Changshui Airport is a hub for China Eastern Airlines, Kunming Airlines, Lucky Air, Sichuan Airlines and Ruili
Airlines.
</item 19>

<item 20>
Joseph Begich
Joseph R. Begich (born January 17, 1930) is an American former politician in the state of Minnesota.

 He was born in Eveleth, Minnesota.

 He is an alumnus of the Northwest School of Agriculture, and is a grain and livestock farmer.

 He served in the House of Representatives for District 6A from 1975 to 1982 and for District 6B from 1983 to 1992.

 He is married to Carolyn and has one daughter.

 He is the brother of former United States Congressman from Alaska, Nick Begich, and the uncle of former United States Senator from Alaska, Mark Begich.
</item 20>
=== END ITEM id=d99ce3daf014f74a ===

=== ITEM id=1e99541e4e103849 ===
Gold sentences and facts:
Sentence 0: Eugène Ionesco (born Eugen Ionescu, ] ; 26 November 1909 – 28 March 1994) was a Romanian-French playwright who wrote mostly in French, and one of the foremost figures of the French Avant-garde theatre.
  Fact 0.0: Eugène Ionesco was born Eugen Ionescu.
  Fact 0.1: Eugène Ionesco was born on 26 November 1909.
  Fact 0.2: Eugène Ionesco died on 28 March 1994.
  Fact 0.3: Eugène Ionesco was a Romanian-French playwright.
  Fact 0.4: Eugène Ionesco wrote mostly in French.
  Fact 0.5: Eugène Ionesco was one of the foremost figures of the French Avant-garde theatre.
Sentence 1: Paul Mark Scott (25 March 19201 March 1978) was an English novelist, playwright, and poet, best known for his monumental tetralogy "The Raj Quartet."
  Fact 1.0: Paul Mark Scott was born on 25 March 1920.
  Fact 1.1: Paul Mark Scott died on 1 March 1978.
  Fact 1.2: Paul Mark Scott was an English novelist.
  Fact 1.3: Paul Mark Scott was an English playwright.
  Fact 1.4: Paul Mark Scott was an English poet.
  Fact 1.5: Paul Mark Scott is best known for his monumental tetralogy "The Raj Quartet."

Retrieved items:
<item 1>
Lonely Planet (play)
Lonely Planet is a two character play written by Steven Dietz.

 The play tells the story of Jody and Carl, two gay men who live in an unnamed American city.

 The play was written during the midst of the AIDS epidemic, which is the central focus of the story, though ultimately the play sends the message that one
should pay attention to the world around them and realize its problems rather than shun it.

 The play heavily references the Eugène Ionesco comedy "The Chairs".
</item 1>

<item 2>
The Possessed (play)
The Possessed (in French Les Possédés) is a play written by Albert Camus in 1959.

 The piece is a theatrical adaptation of Fyodor Dostoyevsky's novel "The Possessed", later renamed "Demons".

 Camus despised nihilism and viewed Dostoyevsky's work as a prophecy about nihilism's devastating effects.

 He directed a production of the play at the Théâtre Antoine in 1959, the year before he died, which he financed in part with the money he received with his
Nobel Prize.

 It was a critical success as well as an artistic and technical tour de force: 33 actors, 4 hours long, 7 sets, 24 scenes.

 The walls could move sideways to reduce the size of each location and the whole stage rotated to allow for immediate set transformations.

 Camus put the painter and set decorator Mayo, who had already illustrated several of his novels (L'Etranger - 1948 Ed.)

, in charge of the demanding task of designing these multiple and complex theater sets
</item 2>

<item 3>
The entries survey literature, theatre, film, music, and curiosities: French Decadence favored artifice and excess; Camus staged Dostoyevsky’s *The Possessed*
in 1959; Algren won the 1950 National Book Award; Poe satirized Gothic fiction; Moorcock wrote Elric and science-fiction novels; Nin’s diaries and erotica
appeared partly posthumously. Wilde’s *Dorian Gray* faced censorship and condemnation. Verne’s
</item 3>

<item 4>
Theatre Organization of Cyprus (THOC), founded in 1970, promotes theatre and international artistic relations; it is governed by a presidentially appointed
board. Copenhagen’s Tivoli Concert Hall, designed by Frits Schlegel and Hans Hansen, opened in 1956. Czech dissident, playwright and writer Václav Havel became
Czechoslovakia’s last president (1989–92) and the Czech Republic’s first (1993–2003). A
</item 4>

<item 5>
The Killer (play)
The Killer (French: Tueur sans gages , sometimes translated "The Killer without Reason" or "The Killer without Cause") is a play written by Eugène Ionesco in
1958.

 It is the first of Ionesco's Berenger plays, the others being "Rhinocéros" (1959), "Exit the King" (1962), and "A Stroll in the Air" (1963).
</item 5>

<item 6>
Jacques Natanson
French writer Jacques Natanson (15 May 1901 – 19 May 1975) first became involved in the movies in 1929 when one of his plays was adapted for the screen.

 He enjoyed a fruitful collaboration with Max Ophüls, on such films as "La Ronde" (1951, earning an Academy Award nomination), "Le Plaisir" (1952) and "Lola
Montès" (1955).
</item 6>

<item 7>
The entries survey theatre, film and literary figures/works: Boucicault’s 1860 Irish melodrama *The Colleen Bawn*; director Jules Wright and actress-filmmaker
Laura Bayley; films including *Summer Holiday*, *Trio*, *Julia*, *The King and I*, and *Anna and the King of Siam*; and plays by Lillian Hellman, Steven Dietz,
Aphra Behn, John Burgoyne, and Thornton
</item 7>

<item 8>
Scott Poulson-Bryant
Scott Poulson-Bryant is an award-winning American journalist and author.

 One of the co-founding editors of Vibe magazine in 1992 (and the editor who gave the magazine its name), Poulson-Bryant's journalism, profiles, reviews, and
essays have appeared in such publications as the "New York Times", "the Village Voice", "Rolling Stone", "Spin", "Essence", "Ebony", and "The Source".

 He is the author of "HUNG: A Meditation on the Measure of Black Men in America" (published by Doubleday Books in 2006) and a novel called "The VIPs".
</item 8>

<item 9>
Paride ed Elena
Paride ed Elena (] ; "Paris and Helen") is an opera by Christoph Willibald Gluck.

 It is the third of Gluck's so-called reform operas for Vienna, following "Alceste" and "Orfeo ed Euridice", and the least often performed of the three.

 Like its predecessors, the libretto was written by Ranieri de' Calzabigi.

 The opera tells the story of the events between the Judgment of Paris and the flight of Paris and Helen to Troy.

 It was premiered at the Burgtheater in Vienna on 3 November 1770.
</item 9>

<item 10>
Eugène Ionesco
Eugène Ionesco (born Eugen Ionescu, ] ; 26 November 1909 – 28 March 1994) was a Romanian-French playwright who wrote mostly in French, and one of the foremost
figures of the French Avant-garde theatre.

 Beyond ridiculing the most banal situations, Ionesco's plays depict the solitude and insignificance of human existence in a tangible way.
</item 10>

<item 11>
The New Tenant
The New Tenant (French: "Le Nouveau Locataire" ) is a play written by Eugène Ionesco in 1955.

 The central image is common to many Ionesco plays: something accumulates on stage and overwhelms the characters.

 In this case its furniture.

 The main characters are a gentleman, a caretaker, and two movers.

 The caretaker talks as the gentleman, the "new tenant" of the title, directs the two movers who continuously bring in furniture.
</item 11>

<item 12>
The Lesson
The Lesson (French: "La Leçon" ) is a one-act play by French-Romanian playwright Eugène Ionesco.

 It was first performed in 1951 in a production directed by Marcel Cuvelier (who also played the Professor).

 Since 1957 it has been in permanent showing at Paris' Théâtre de la Huchette, on an Ionesco double-bill with The Bald Soprano.

 The play is regarded as an important work in the "Theatre of the Absurd".
</item 12>

<item 13>
Bill Scott (author)
William Neville "Bill" Scott OAM (4 October 1923 – 22 December 2005) was an Australian author, folklorist, songwriter, poet and a collector of bush ballads and
Australian folk history.

 He has published anthologies of Australian bush songs, including the best selling book "The Complete Book of Australian Folklore" published in 1976.

 He was awarded the Order of Australia in 1992 for his contributions to folklore, folk music and Australian literature.

 He was considered a living treasure and his anthologies of songs and his donated collections continue his legacy.
</item 13>

<item 14>
Joe Orton
John Kingsley "Joe" Orton (1 January 1933 – 9 August 1967) was an English playwright and author.

 His public career was short but prolific, lasting from 1964 until his death three years later.

 During this brief period he shocked, outraged, and amused audiences with his scandalous black comedies.

 The adjective "Ortonesque" is sometimes used to refer to work characterised by a similarly dark yet farcical cynicism.
</item 14>

<item 15>
Exit the King
Exit the King (French: Le Roi se meurt ) is an absurdist drama by Eugène Ionesco that premiered in 1962.

 It is the third in Ionesco's "Berenger Cycle", preceded by "The Killer" (1958) and "Rhinocéros" (1959), and followed by "A Stroll in the Air" (1963).
</item 15>

<item 16>
Paul Scott (novelist)
Paul Mark Scott (25 March 19201 March 1978) was an English novelist, playwright, and poet, best known for his monumental tetralogy "The Raj Quartet."

 His novel "Staying On" won the Booker Prize for 1977.
</item 16>

<item 17>
The Decadent Movement, originating in late-19th-century France, prized excess, artificiality, perversion, skepticism, and creativity over nature and logic; key
examples include Rops and Huysmans’s *Against Nature*. In 1959 Camus adapted Dostoyevsky’s *The Possessed*, directing an acclaimed, technically ambitious
four-hour production. Ionesco, a Romanian-French absurdist playwright, explored human insignificance in works including *The Lesson*, *
</item 17>

<item 18>
Scott Free Productions
Scott Free Productions is a British film and television production company founded by filmmakers and brothers Ridley Scott and Tony Scott.

 They formed the feature film development company Percy Main Productions in 1980, naming the company after the English village Percy Main, where their father
grew up.

 The company was renamed to Scott Free Productions in 1995.

 Scott Free has produced films ranging from the 2000 Hollywood blockbuster "Gladiator" (2000) to "smaller pictures" like "Cracks" (2009).

 Between productions of "White Squall" (1996) and "G.I. Jane" (1997), Ridley Scott reorganized the company.
</item 18>

<item 19>
Victims of Duty
Victims of Duty (French: Victimes du Devoir ) is a one-act play written in 1953 by French-Romanian playwright Eugène Ionesco.

 An early work, it has not received the notoriety of his other works.

 The play is in the Theatre of the Absurd style, of which Ionesco was a pioneer.
</item 19>

<item 20>
Dramaturgy (sociology)
Dramaturgy is a sociological perspective commonly used in microsociological accounts of social interaction in everyday life.

 The term was first adapted into sociology from the theatre by Erving Goffman, who developed most of the related terminology and ideas in his 1959 book, "The
Presentation of Self in Everyday Life".

 Kenneth Burke, whom Goffman would later acknowledge as an influence, had earlier presented his notions of dramatism in 1945, which in turn derives from
Shakespeare.

 However, the fundamental difference between Burke's and Goffman's view is that Burke believed that life was in fact theatre, whereas Goffman viewed theatre as
a metaphor.

 If we imagine ourselves as directors observing what goes on in the theatre of everyday life, we are doing what Goffman called dramaturgical analysis, the study
of social interaction in terms of theatrical performance.
</item 20>
=== END ITEM id=1e99541e4e103849 ===

=== ITEM id=3458d3d5aa1b4639 ===
Gold sentences and facts:
Sentence 0: German autobahns have no federally mandated speed limit for some classes of vehicles . However , limits are posted ( and enforced ) in areas that are urbanized , substandard , accident - prone , or under construction . On speed - unrestricted stretches , an advisory speed limit ( Richtgeschwindigkeit ) of 130 kilometres per hour ( 81 mph ) applies . While going faster is not illegal as such in the absence of a speed limit , it can cause an increased liability in the case of an accident ; courts have ruled that an `` ideal driver '' who is exempt from absolute liability for `` inevitable '' tort under the law would not exceed Richtgeschwindigkeit .
  Fact 0.0: German autobahns have no federally mandated speed limit for some classes of vehicles.
  Fact 0.1: Speed limits are posted in areas that are urbanized.
  Fact 0.2: Speed limits are posted in areas that are substandard.
  Fact 0.3: Speed limits are posted in areas that are accident-prone.
  Fact 0.4: Speed limits are posted in areas that are under construction.
  Fact 0.5: Posted speed limits are enforced.
  Fact 0.6: On speed-unrestricted stretches, an advisory speed limit applies.
  Fact 0.7: The advisory speed limit is called Richtgeschwindigkeit.
  Fact 0.8: The advisory speed limit is 130 kilometres per hour (81 mph).
  Fact 0.9: Going faster is not illegal as such in the absence of a speed limit.
  Fact 0.10: Going faster can cause an increased liability in the case of an accident.
  Fact 0.11: Courts have ruled that an 'ideal driver' is exempt from absolute liability for 'inevitable' tort under the law.
  Fact 0.12: Courts have ruled that an 'ideal driver' would not exceed Richtgeschwindigkeit.

Retrieved items:
<item 1>
Autobahn
mobile cranes , tank transporters etc . ) often have a maximum design speed of 62 km / h ( 39 mph ) ( usually denoted by a round black - on - white sign with ``
62 '' on it ) , along with flashing orange beacons to warn approaching cars that they are travelling slowly . There is no general minimum speed but drivers are
not allowed to drive at an unnecessarily low speed as this would lead to significant traffic disturbance and an increased collision risk . Public debate ( edit
) German national speed limits have a historical association with war - time restrictions and deprivations , the Nazi era , and the Soviet era in East Germany .
`` Free driving for free citizens '' ( `` freie Fahrt für freie Bürger '' ) , a slogan promoted by the German Auto Club since the 1970s , is a popular slogan
among those opposing autobahn speed restrictions .
</item 1>

<item 2>
Autobahn
In 2006 , speeds were recorded using automated detection loops in the State of Brandenburg at two points : on a six - lane section of A9 near Niemegk with a 130
km / h ( 81 mph ) advisory speed limit ; and on a four - lane section of A10 bypassing Berlin near Groß Kreutz with a 120 km / h ( 75 mph ) mandatory limit .
</item 2>

<item 3>
Autobahn
, 130 km / h ( 81 mph ) freeway advisory limit , 100 km / h ( 62 mph ) on other rural roads , and 0.05 percent BAC ) . Since reunification ( edit ) In 1993 ,
the Social democratic - Green Party coalition controlling the State of Hesse experimented with a 90 km / h ( 56 mph ) limit on autobahns and 80 km / h ( 50 mph
) on other rural roads . These limits were attempts to reduce ozone pollution . During his term of office ( 1998 to 2005 ) as Chancellor of Germany , Gerhard
Schröder opposed an autobahn speed limit , famously referring to Germany as an Autofahrernation ( a `` nation of drivers '' ) . In October 2007 , at a party
congress held by the Social Democratic Party of Germany , delegates narrowly approved a proposal to introduce a blanket speed limit of 130 km / h ( 81 mph ) on
all German autobahns .
</item 3>

<item 4>
Autobahn
Truck stop Scandinavian Park off the A 7 Rest area Dammer Berge on the A 1 Rest areas and truck stops are marked several times , starting several kilometres in
advance , and with larger signs that often include icons announcing what kinds of facilities travellers can expect . Speed limits ( edit ) Autobahn with three
separate lanes in each direction and an emergency lane On the autobahns there is an advisory speed limit ( Richtgeschwindigkeit ) of 130 km / h ( unless
otherwise regulated by signs ) . The `` limits no longer apply '' ( Ende aller Streckenverbote ) sign , indicating a return to the default speed , while lifting
all other limits as well ( all limits are indicated by round signs with red border ) . GPS tracks colored according to speed show considerable speed differences
at an autobahn crossing Germany 's autobahns are famous for being among the few public roads in the world without blanket speed limits for cars and motorcycles
. As such , they are important German cultural identifiers , `` ... often mentioned in hushed , reverential tones by motoring enthusiasts and looked at with a
mix of awe and terror by outsiders . '' Some speed limits are implemented on different autobahns .
</item 4>

<item 5>
Autobahn
The penalty increase followed uproar after an infamous fatal crash on Autobahn 5 in 2003 . In a traffic jam , drivers must form an emergency lane (
Rettungsgasse ) to allow emergency services to reach the scene of an accident . This improvised alley is to be created on the dividing line between the two
leftmost lanes . It is unlawful to stop for any reason on the autobahn , except for emergencies and when unavoidable , like traffic jams or being involved in an
accident . This includes stopping on emergency lanes . Running out of fuel is considered an avoidable occurrence , as by law there are petrol stations directly
on the autobahn approximately every 50 -- 55 km ( 31 -- 34 mi ) . Drivers may face fines and up to six months ' suspension , should it come to a stop that was
deemed unnecessary by the police . In some cases ( if there is a direct danger to life and limb or property e.g. cars and highway infrastructure ) it may also
be considered a crime and the driver could receive a prison sentence ( up to 5 years ) . Overtaking on the right ( undertaking ) is strictly forbidden , except
when stuck in traffic jams .
</item 5>

<item 6>
Autobahn
Tarek Al - Wazir , head of the Green Party in Hesse , and currently the Hessian Transport Minister has stated that `` the speed limit in Germany has a similar
status as the right to bear arms in the American debate ... At some point , a speed limit will become reality here , and soon we will not be able to remember
the time before . It 's like the smoking ban in restaurants . '' Early history ( edit ) The Weimar Republic had no federally required speed limits . The first
crossroads - free road for motorized vehicles only , now A555 between Bonn and Cologne , had a 120 km / h ( 75 mph ) limit when it opened in 1932 . In October
1939 , the Nazis instituted the first national maximum speed limit , throttling speeds to 80 km / h ( 50 mph ) in order to conserve gasoline for the war effort
. After the war , the four Allied occupation zones established their own speed limits until the divided East German and West German republics were constituted
in 1949 ; initially , the Nazi speed limits were restored in both East and West Germany .
</item 6>

<item 7>
Autobahn
In 2015 , the left - green coalition government of Thuringia declared that a general autobahn limit was a Federal matter ; Thuringia would not unlaterally
impose a general Statewide limit , although the Thuringian environmental minister had recommended a 120 kilometres per hour ( 75 mph ) limit . In late 2015 ,
Winfried Hermann , Baden - Württemberg 's Green minister of transportation , promised to impose a trial speed limit of 120 kilometres per hour ( 75 mph ) on
about 10 % of the state 's autobahns beginning in May 2016 . However , the ruling green - social democratic coalition lost its majority in the March 2016
elections ; while Mr Hermann retained his post in the new Green -- Christian Democratic government , he put aside preparations for a speed limit due to
opposition from his new coalition partners . Safety ( edit ) In 2014 , autobahns carried 31 % of motorized road traffic while accounting for 11 % of Germany 's
traffic deaths .
</item 7>

<item 8>
Autobahn
Adjacent nations with unlimited speed autobahns , Austria and Switzerland , imposed permanent 130 km / h ( 81 mph ) limits after the crisis . However , after
the crisis eased in 1974 , the upper house of the German parliament , which was controlled by conservative parties , successfully resisted the imposition of a
permanent mandatory limit supported by Chancellor Brandt . The upper house insisted on a 130 km / h ( 81 mph ) recommended limit until a thorough study of the
effects of a mandatory limit could be conducted . Accordingly , the Federal Highway Research Institute conducted a multiple - year experiment , switching
between mandatory and recommended limits on two test stretches of autobahn . In the final report issued in 1977 , the Institute stated the mandatory speed limit
could reduce the autobahn death toll but there would be economic impacts , so a political decision had to be made due to the trade - offs involved . At that
time , the Federal Government declined to impose a mandatory limit . The fatality rate trend on the German autobahn mirrored those of other nations ' motorways
that imposed a general speed limit .
</item 8>

<item 9>
Speed limit
This speed zone is scheduled to be activated November 2016 . Roads without speed limits ( edit ) German border crossing sign showing 50 km / h ( 31 mph ) limit
in built - up areas , 100 km / h ( 62 mph ) in rural areas , but a legal advisory 130 km / h ( 81 mph ) limit for the Autobahn ( motorway ) , increasing
liability in the case of an accident from driving faster Just over half of the German autobahns have only an advisory speed limit ( called in German
Richtgeschwindigkeit ) , 15 % have temporary speed limits due to weather or traffic conditions and 33 % have permanent speed limits , according to 2008
estimates . German federal highways and any road outside of towns which is either a dual carriageway or features at least two lanes per direction do have a
general speed limit of 100 km / h . Usually it is reduced to 80 km / h at Allée - streets ( federal highways bordered by trees or bushes on one or both sites )
.
</item 9>

<item 10>
Autobahn
The world record of 432 kilometres per hour ( 268 mph ) set by Rudolf Caracciola on this stretch just prior to the accident remains one of the highest speeds
ever achieved on a public motorway . A similar intent in the 1930s existed for a ten - kilometre stretch of what is today Bundesautobahn 9 just south of Dessau
-- called the Dessauer Rennstrecke -- had bridges with no piers , meant for land speed record cars like the Mercedes - Benz T80 to have made a record attempt in
January 1940 , abandoned due to the outbreak of World War II in Europe four months earlier .
</item 10>

<item 11>
Autobahn
The official German term is Bundesautobahn ( plural Bundesautobahnen , abbreviated BAB ) , which translates as `` federal motorway '' . The literal meaning of
the word Bundesautobahn is `` Federal Auto ( mobile ) Track '' . German autobahns have no federally mandated speed limit for some classes of vehicles . However
, limits are posted ( and enforced ) in areas that are urbanized , substandard , accident - prone , or under construction . On speed - unrestricted stretches ,
an advisory speed limit ( Richtgeschwindigkeit ) of 130 kilometres per hour ( 81 mph ) applies . While going faster is not illegal as such in the absence of a
speed limit , it can cause an increased liability in the case of an accident ; courts have ruled that an `` ideal driver '' who is exempt from absolute
liability for `` inevitable '' tort under the law would not exceed Richtgeschwindigkeit . A 2008 estimate reported that 52 % of the autobahn network had only
the advisory speed limit , 15 % had temporary speed limits due to weather or traffic conditions , and 33 % had permanent speed limits .
</item 11>

<item 12>
Autobahn
These limiters can be deactivated , so speeds up to 300 km / h ( 190 mph ) might arise on the German autobahn , but due to other traffic , such speeds are
generally not attainable except during certain times like between 10 p.m. and 6 a.m. or on Sundays ( when trucks drivers have to rest by law ) . Furthermore ,
there are certain autobahn sections which are known for having light traffic , making such speeds attainable during most days ( especially some of those located
in Eastern Germany ) . Most unlimited sections of the autobahn are located outside densely populated areas . Vehicles with a top speed less than 60 km / h ( 37
mph ) ( such as quads , low - end microcars , and agricultural / construction equipment ) are not allowed to use the autobahn , nor are motorcycles and scooters
with low engine capacity regardless of top speed ( mainly applicable to mopeds which are typically limited to 25 or 45 km / h anyway ) . To comply with this
limit , heavy - duty trucks in Germany ( e.g. mobile cranes , tank transporters etc . )
</item 12>

<item 13>
Autobahn
Certain stretches have lower speed limits during wet weather . Some areas have a speed limit of 120 km / h ( 75 mph ) in order to reduce noise pollution during
overnight hours ( usually 10pm -- 6am ) or because of increased traffic during daytime ( 6am -- 8pm ) . Dynamic traffic signs on an Autobahn Some limits were
imposed to reduce pollution and noise . Limits can also be temporarily put into place through dynamic traffic guidance systems that display the according
message . More than half of the total length of the German autobahn network has no speed limit , about one third has a permanent limit , and the remaining parts
have a temporary or conditional limit . Some cars with very powerful engines can reach speeds of well over 300 km / h ( 190 mph ) . Major German car
manufacturers , except Porsche , follow a gentlemen 's agreement by electronically limiting the top speeds of their cars -- with the exception of some top of
the range models or engines -- to 250 km / h ( 155 mph ) .
</item 13>

<item 14>
Autobahn
Der Spiegel . 2008 - 04 - 09 . Retrieved 2014 - 03 - 21 . From now on , the maximum speed allowed is 120 kilometers per hour ( 75 miles per hour ) . In
practical terms , the change is not a big one -- it only affects 11 kilometers ( 6.8 miles ) of autobahn connecting the cities of Bremen and Bremerhaven . The
rest of the tiny city - state 's 49 kilometers ( 30.5 miles ) of autobahn has long had speed restrictions aimed at fighting congestion , noise and pollution .
Jump up ^ Manfred Kühnappel . `` Als erstes Bundesland : Bremen führt Tempolimit ein '' . RP ONLINE . Retrieved 14 April 2016 . Jump up ^ Chris Wevers . ``
Tensions Rise in The Heartland of German Automotive Industry '' . GTspirit . Retrieved 14 April 2016 . Jump up ^ `` bw-fairs.de : The automotive industry in
Baden - Württemberg '' . Retrieved 14 April 2016 .
</item 14>

<item 15>
Autobahn
The Federal Road Research Institute ( Bundesanstalt für Straßenwesen ) solicited information about speed regulations on autobahns from the sixteen States and
reported the following , comparing the years 2006 and 2008 : Parameter 2006 2008 Change Autobahn Carriageway - Km 24,735 km 25,240 km + 505 km Advisory Limit
Only 69.2 % 65.5 % - 580 km Variable Limit ( with Advisory Maximum ) 4.2 % 4.1 % - 5 km Permanent or Conditional Speed Limit 26.7 % 30.4 % + 1,090 km Except at
construction sites , the general speed limits , where they apply , are usually between 100 km / h ( 62 mph ) and 130 km / h ( 81 mph ) ; construction sites
usually have a speed limit of 80 km / h ( 50 mph ) but the limit may be as low as 60 km / h ( 37 mph ) . In rare cases , sections may have limits of 40 km / h (
25 mph ) , or on one ramp 30 km / h ( 19 mph ) .
</item 15>

<item 16>
Autobahn
Retrieved 14 April 2016 . Jump up ^ `` Autobahn speed limits : Germany 's love of the fast lane '' . BBC News . Retrieved 14 April 2016 . Jump up ^ `` Vorerst
kein generelles Tempolimit auf Autobahnen ( For Now , No General Speed Limit on Autobahns ) '' . Stuttgarter Zeitung. 2011 - 08 - 20 . Retrieved 2014 - 04 - 07
. Die grün - rote Landesregierung plant kein generelles Tempolimit auf den Autobahnen .
</item 16>

<item 17>
Autobahn
Some speed limits are implemented on different autobahns . Certain limits are imposed on some classes of vehicles : 60 km / h ( 37 mph ) Buses carrying standing
passengers Motorcycles pulling trailers 80 km / h ( 50 mph ) Vehicles with maximum allowed weight exceeding 3.5 t ( except passenger cars ) Passenger cars and
trucks with trailers Buses 100 km / h ( 62 mph ) Passenger cars pulling trailers certified for 100 km / h Buses certified for 100 km / h not towing trailers
Additionally , speed limits are posted at most on - and off - ramps and interchanges and other danger points like sections under construction or in need of
repair . Where no general limit is required , the advisory speed limit is 130 km / h ( 81 mph ) , referred to in German as the Richtgeschwindigkeit . The
advisory speed is not enforceable ; however , being involved in an accident driving at higher speeds can lead to the driver being deemed at least partially
responsible due to `` increased operating danger '' ( Erhöhte Betriebsgefahr ) .
</item 17>

<item 18>
Autobahn
However , Baden - Württemberg is an important location for the German motor industry , including the headquarters of Daimler AG and Porsche ; the ruling
coalition ultimately decided against a state - level limit on its 675 kilometres ( 419 mi ) of speed - unlimited roads -- arguing for nationwide speed limit
instead . In 2014 , the conservative - liberal ruling coalition of Saxony confirmed its rejection of a general speed limit on autobahns , instead advocating
dynamic traffic controls where appropriate . Between 2010 and 2014 in the State of Hesse , transportation ministers Dieter Posch and his successor Florian
Rentsch , both members of the Free Democratic Party , removed or raised speed limits on several sections of autobahn following regular 5 - year reviews of speed
limit effectiveness ; some sections just prior to the installation of Tarek Al - Wazir ( Green Party ) as Transportation Minister in January 2014 as part of an
uneasy CDU - green coalition government .
</item 18>

<item 19>
Autobahn
Vorerst , denn grundsätzlich unterstützt Verkehrsminister Winfried Hermann ( Grüne ) Initiativen auf Bundesebene , die eine flächendeckende
Geschwindigkeitsbegrenzung auf Autobahnen in Deutschland vorsehen , wie aus seiner Antwort auf eine Landtagsanfrage der FDP - Fraktion hervorgeht ... Auf den
2078 Kilometer langen Autobahnen in Baden - Württemberg bestehen nach Angaben des Ministers auf 726 Kilometern Tempolimits. 65 Prozent seien frei ; auf 35
Prozent sind Geschwindigkeiten bis 120 Stundenkilometer erlaubt . ( The Red - Green ruling coalition plans no general speed limit on autobahns , instead
supporting the proposal of Transportation Minister Winfried Hermann ( Green Party ) to impose a Federal limit , said the government in response to a
parliamentary question by the Free Democratic Party ... Of the 2,078 carriageway - kilometres of Baden - Württemberg autobahns , 726 kilometres have speed
limits .
</item 19>

<item 20>
Autobahn
After the world wars ( edit ) In December 1952 the West German legislature voted to abolish all national speed limits , seeing them as Nazi relics , reverting
to State - level decisions . National limits were reestablished incrementally . The 50 km / h ( 31 mph ) urban limit was enacted in 1956 , effective in 1957 .
The 100 km / h ( 62 mph ) limit on rural roads -- except autobahns -- became effective in 1972 . Oil crisis of the 1970s ( edit ) Just prior to the 1973 oil
crisis , Germany , Switzerland , and Austria all had no general speed restriction on autobahns . During the crisis , like other nations , Germany imposed
temporary speed restrictions ; for example , 100 km / h ( 62 mph ) on autobahns effective November 13 , 1973 . Automakers projected a 20 % plunge in sales ,
which they attributed in part to the lowered speed limits . The 100 km / h limit championed by Transportation Minister Lauritz Lauritzen lasted 111 days .
</item 20>
=== END ITEM id=3458d3d5aa1b4639 ===
