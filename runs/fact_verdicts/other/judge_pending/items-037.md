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

=== ITEM id=f7225933678c1a1d ===
Gold sentences and facts:
Sentence 0: No. in series No. in season Title Directed by Written by Original air date Production code U.S. viewers ( millions ) 156 `` Playing Dead '' Michael Smith Antoinette Stella April 19 , 2009 ( 2009 - 04 - 19 ) ( USA ) May 6 , 2009 ( 2009 - 05 - 06 ) ( NBC ) 08009 4.57 Detectives Goren and Eames investigate the shooting of Stacy Hayes - Fitzgerald and her boyfriend Rick Siebert , two drug addicts who are blackmailing Stacy 's stepfather , Neil Hayes - Fitzgerald ( Scott Cohen ) , a politician running for mayor . Rick was killed in the shooting , but Stacy survived by playing dead for hours under his bleeding corpse until they were found by Stacy 's mother , Josie . After returning home from the hospital , Stacy attempts to commit suicide . After seeing how she reacts when Neil is around , Goren asks Stacy if she has been abused , but she denies it . Goren discovers that Stacy and her family moved to Switzerland for a year when she was in high school , and realizes that Stacy 's younger sister Sophie is actually her daughter by Neil . While questioning Neil and his mother , Camille ( Kathy Baker ) , it is revealed that she had Rick killed because he was threatening to expose Neil 's family scandal , thwarting his mayoral bid . 157 `` Rock Star '' Bill D'Elia Ed Zuckerman April 26 , 2009 ( 2009 - 04 - 26 ) ( USA ) May 13 , 2009 ( 2009 - 05 - 13 ) ( NBC ) 08008 4.10 Detective Wheeler and her new partner , Detective Zack Nichols , investigate the stabbing of an artist , who was found in a neighborhood rife with ethnic tensions . 158 `` Identity Crisis '' Michael Smith Pamela Wechsler May 3 , 2009 ( 2009 - 05 - 03 ) ( USA ) May 20 , 2009 ( 2009 - 05 - 20 ) ( NBC ) 08005 3.14 Two young brothers live with their schizophrenic mother , who dies in the bathtub by electrocution . They are questioned about the turn of events , and the younger brother Anthony tells police that he saw his brother Tommy push the electric heater into the tub . The two are subsequently separated and put into foster care . Twenty years later , Anthony reappears in Tommy 's life , and Tommy responds by shooting him . Goren and Eames are brought in to investigate the murder , and Rodgers tells them that the victim , Anthony , was dying from lymphoma . Meanwhile , over the years Tommy ( Sam Trammell ) has been living a mysterious life , pretending that he is a graduate of Princeton University and taking on false identities . He rents a house on Nantucket under the name Tyler Chisholm , and the owner 's daughter takes a liking to him . The owner is suspicious and runs a background credit check on `` Tyler . '' The credit check is reported to the detectives , as Tyler Chisholm was one of the names noted when interviewing people at the Princeton Eating Club . They travel to Nantucket , where they find Tommy and take him into custody . Back in New York , Eames questions the owner 's daughter and asks if there was anything strange or out of the ordinary that she could recall . She tells Eames that she remembers Tommy throwing something into the water and staring at it . Goren then questions Tommy and reveals that Anthony did not return to bring back old memories and haunt Tommy , but to make amends because of his imminent death . 159 `` In Treatment '' Jean de Segonzac Timothy J. Lea May 10 , 2009 ( 2009 - 05 - 10 ) ( USA ) May 27 , 2009 ( 2009 - 05 - 27 ) ( NBC ) 08010 3.14 Detectives Nichols and Wheeler investigate the murder of a Wall Street executive who is murdered during a gala . Nichols believes that his company is more involved with the case than they have admitted to the police . During the investigation the detectives discover that news of a falling stock , which plunged more after news of a fraud investigation , is tied to this murder . However , their investigation leads them to a treatment clinic , where their prime suspect is under the care of a controlling psychiatrist ( Dennis Boutsikaris ) . 160 5 `` Faithfully '' Jean de Segonzac Antoinette Stella May 17 , 2009 ( 2009 - 05 - 17 ) ( USA ) June 29 , 2009 ( 2009 - 06 - 29 ) ( NBC ) 08001 3.70 When a devout celebrity doctor is murdered , Goren and Eames enter the unexpectedly steamy world behind the pulpit . 161 6 `` Astoria Helen '' Norberto Barba Timothy J. Lea May 31 , 2009 ( 2009 - 05 - 31 ) ( USA ) July 6 , 2009 ( 2009 - 07 - 06 ) ( NBC ) 08004 3.97 A charming con man named Joe Gallagher ( Creighton James ) targets a lonely , single mother named Helen Bramer ( Arija Bareikis ) to try to hit an armored truck carrying millions of dollars , Bramer worked for the company of the armored truck . Detectives Nichols and Wheeler investigate when one of the con man 's partners dies weeks later in a bomb blast . Bramer and Gallagher become the prime suspects in the case when a van owner named Frank Stroup ( Domenick Lombardozzi ) is ripped off and later shot . But the detectives later learn that Bramer and Gallagher are n't the prime suspects when Bramer 's son Kevin gets abducted by Frank Stroup , and to rescue the boy , Detective Nichols has to put himself in the middle of a hostage situation . 162 7 `` Folie à Deux '' David Manson Michael S. Chernuchin June 7 , 2009 ( 2009 - 06 - 07 ) ( USA ) July 13 , 2009 ( 2009 - 07 - 13 ) ( NBC ) 08003 4.01 Detectives Goren and Eames investigate when a couple 's 2 - year - old daughter mysteriously disappears from her room during a robbery at the hotel , where her parents dined . They learn that a family member ( Lynn Redgrave ) is financially supporting the couple , while also dying of a heart condition . Glass fragments and a stolen key - card become substantial evidence which leads them to the robber , although there is no child with him . Further investigation leads Goren and Eames to receive a ransom call . However , they learn that someone relatively close to the family was taking advantage of the crime , attempting to win money over in the process . The detectives find out the parents have been giving a false description . There never was a child at the hotel . As they uncover a shocking conspiracy , Goren and Eames learn that the unstable mother ( Piper Perabo ) has been delusional about the months - ago accidental death of her daughter , prompting her husband ( Luke Kirby ) to exploit her condition in order to continue receiving financial support from his rich but childless aunt . Partially inspired by the Madeleine McCann and Caylee Anthony cases . 163 8 `` The Glory That Was ... '' Norberto Barba Robert Nathan June 14 , 2009 ( 2009 - 06 - 14 ) ( USA ) July 20 , 2009 ( 2009 - 07 - 20 ) ( NBC ) 08002 4.14 What should have been a simple meeting turns to murder , leaving Detectives Wheeler and Nichols to question an embassy , a security company , the victim 's relatives , and how it all connects to the Olympic Site Selection Committee . This episode is omitted in the DVD release of season 8 . 164 9 `` Family Values '' Jean de Segonzac Teleplay by : Walon Green Story by : Walon Green & Antoinette Stella June 21 , 2009 ( 2009 - 06 - 21 ) ( USA ) August 3 , 2009 ( 2009 - 08 - 03 ) ( NBC ) 08015 3.44 When a flier from a local Catholic high school drama production connects three murders , Detectives Goren and Eames are back on the case to understand the psychology of a religious fanatic before he claims another victim . 165 10 `` Salome in Manhattan '' `` Salome '' Steve Shill Andrew Lipsitz June 28 , 2009 ( 2009 - 06 - 28 ) ( USA ) August 10 , 2009 ( 2009 - 08 - 10 ) ( NBC ) 08006 N / A A celebrity chef 's star is on the rise as he plans the opening of a trendy restaurant with powerful partners . Yet his world is upended when his tabloid - friendly , gorgeous girlfriend and business partner is killed under mysterious circumstances . Detectives Nichols and Wheeler enter the seductive world of power and privilege and discover desperation and murder , but the more they learn about the victim and the men in her life , the more they learn about who the true killer is . 166 11 `` Lady 's Man '' Ken Girotti Michael S. Chernuchin June 28 , 2009 ( 2009 - 06 - 28 ) ( USA ) August 17 , 2009 ( 2009 - 08 - 17 ) ( NBC ) 08011 N / A Detectives Goren and Eames are back on the case to investigate the killing of a man who became famous for dodging a murder conviction because of a mishandled trial . The man spun his notoriety into a TV show but turned up dead on his birthday . Eames had worked the case of his first wife 's murder 10 years earlier . The case also involves an ADA ( Raul Esparza ) who has proven a thorn in Eames ' side more than once . 167 12 `` Passion '' Jonathan Herron Michael S. Chernuchin July 12 , 2009 ( 2009 - 07 - 12 ) ( USA ) August 24 , 2009 ( 2009 - 08 - 24 ) ( NBC ) 08012 3.47 Egocentric poet Jacob Garrety ( Will Chase ) would do anything to keep his poetry journal , `` The Village Quarterly '' , afloat . When foundation president Don McCallum shows up and announces he is cutting funding to the journal , Jacob appeals to assistant and lover Lauren to use her sexuality to change Don 's mind . Though reluctant , she agrees . While Jacob enjoys the advances of arts patron Sandra Dunbar ( Sarah Rafferty ) at a poetry reading , Lauren carries out Jacob 's wish , and winds up dead on the street . Detectives Nichols and Wheeler discover the deadly passion that exists behind the arts . 168 13 `` All In '' David Manson Teleplay by : Pamela Wechsler , Antoinette Stella , & Walon Green Story by : Pamela Wechsler July 19 , 2009 ( 2009 - 07 - 19 ) ( USA ) August 31 , 2009 ( 2009 - 08 - 31 ) ( NBC ) 08013 4.14 When poker genius Josh Snow ( Aaron Stanford ) loses $80,000 in a card game , backer and bookie Lou Cardinale ( Boris McGiver ) forces him into collections to work off the losses . Lou gives him a . 38 and a box of blanks to extract gambling debts , and sends along his mistress , Angela ( Aleksa Palladino ) , to keep an eye on the money . When Josh first collects from a guy in the local neighborhood , he shoots a blank at him . The guy gave him twenty thousand dollars and then he collects from Kip McGonagle ( Robert Leeshock ) . He fires the gun expecting a blank , but a real bullet kills Kip in the street . Detectives Goren and Eames , who know Snow from a former case ( identical historical plot elements , but different actor and character 's name , from season five 's `` Cruise to Nowhere '' ) , enter an elaborate game where they must join in the play , or be played . 169 14 `` Major Case '' Chris Zalla Andrew Lipsitz July 26 , 2009 ( 2009 - 07 - 26 ) ( USA ) August 31 , 2009 ( 2009 - 08 - 31 ) ( NBC ) 08014 4.63 A drug dealer is killed the night before she plans to leave town to live on her cousin 's farm . After Wheeler goes into labor , Eames pairs up with Nichols to investigate and find the girl 's killer . But when Nichols suspects the girl 's killer is an old friend ( Dylan Baker ) who works in the medical examiner 's office , Nichols does all he can to prove that he killed the victim , but it could cost Nichols his job in the process . Last episode to feature Julianne Nicholson ( Detective Megan Wheeler ) ; she is replaced by Kathryn Erbe ( Detective Alexandra Eames ) for the remainder of season eight . As of season nine , she is replaced by Saffron Burrows ( Detective Serena Stevens ) . 170 15 `` Alpha Dog '' Norberto Barba Walon Green August 2 , 2009 ( 2009 - 08 - 02 ) ( USA ) September 7 , 2009 ( 2009 - 09 - 07 ) ( NBC ) 08007 4.23 A hunky posterboy with a million - dollar torso has what others crave : sex appeal . When he shows up dead after a night of sex and drugs with an elusive woman , detectives Goren and Eames uncover the sexual paranoia behind the murder . 171 16 `` Revolution '' John David Coles Michael S. Chernuchin August 9 , 2009 ( 2009 - 08 - 09 ) ( USA ) September 7 , 2009 ( 2009 - 09 - 07 ) ( NBC ) 08016 4.83 A revolutionary plans the kidnapping of a powerful banking executive , but the heist goes wrong and the executive is killed . While probing the murder , Nichols and Eames must also prevent a terrorist campaign . After this episode , Ed Zuckerman and Michael S. Chernuchin leave the show as executive producers . Zuckerman returned to Law & Order as its executive producer and Chernuchin as its co-executive producer . Walon Green takes over as executive producer / show runner for all episodes .
  Fact 0.0: Episode 156, 'Playing Dead', was directed by Michael Smith.
  Fact 0.1: Episode 156, 'Playing Dead', was written by Antoinette Stella.
  Fact 0.2: Episode 156, 'Playing Dead', first aired in the USA on April 19, 2009.
  Fact 0.3: Episode 156, 'Playing Dead', aired on NBC on May 6, 2009.
  Fact 0.4: Episode 156, 'Playing Dead', has production code 08009.
  Fact 0.5: Episode 156, 'Playing Dead', had 4.57 million U.S. viewers.
  Fact 0.6: Detectives Goren and Eames investigate the shooting of Stacy Hayes-Fitzgerald and her boyfriend Rick Siebert.
  Fact 0.7: Stacy Hayes-Fitzgerald and Rick Siebert are two drug addicts who are blackmailing Stacy's stepfather, Neil Hayes-Fitzgerald.
  Fact 0.8: Neil Hayes-Fitzgerald, played by Scott Cohen, is a politician running for mayor.
  Fact 0.9: Rick was killed in the shooting.
  Fact 0.10: Stacy survived the shooting by playing dead for hours under Rick's bleeding corpse.
  Fact 0.11: Stacy was found by her mother, Josie.
  Fact 0.12: After returning home from the hospital, Stacy attempts to commit suicide.
  Fact 0.13: After seeing how Stacy reacts when Neil is around, Goren asks Stacy if she has been abused.
  Fact 0.14: Stacy denies being abused.
  Fact 0.15: Goren discovers that Stacy and her family moved to Switzerland for a year when Stacy was in high school.
  Fact 0.16: Goren realizes that Stacy's younger sister Sophie is actually Stacy's daughter by Neil.
  Fact 0.17: While questioning Neil and his mother, Camille (played by Kathy Baker), it is revealed that Camille had Rick killed.
  Fact 0.18: Camille had Rick killed because Rick was threatening to expose Neil's family scandal, which would thwart Neil's mayoral bid.
  Fact 0.19: Episode 157, 'Rock Star', was directed by Bill D'Elia.
  Fact 0.20: Episode 157, 'Rock Star', was written by Ed Zuckerman.
  Fact 0.21: Episode 157, 'Rock Star', first aired in the USA on April 26, 2009.
  Fact 0.22: Episode 157, 'Rock Star', aired on NBC on May 13, 2009.
  Fact 0.23: Episode 157, 'Rock Star', has production code 08008.
  Fact 0.24: Episode 157, 'Rock Star', had 4.10 million U.S. viewers.
  Fact 0.25: Detective Wheeler and her new partner, Detective Zack Nichols, investigate the stabbing of an artist.
  Fact 0.26: The artist was found in a neighborhood rife with ethnic tensions.
  Fact 0.27: Episode 158, 'Identity Crisis', was directed by Michael Smith.
  Fact 0.28: Episode 158, 'Identity Crisis', was written by Pamela Wechsler.
  Fact 0.29: Episode 158, 'Identity Crisis', first aired in the USA on May 3, 2009.
  Fact 0.30: Episode 158, 'Identity Crisis', aired on NBC on May 20, 2009.
  Fact 0.31: Episode 158, 'Identity Crisis', has production code 08005.
  Fact 0.32: Episode 158, 'Identity Crisis', had 3.14 million U.S. viewers.
  Fact 0.33: Two young brothers live with their schizophrenic mother, who dies in the bathtub by electrocution.
  Fact 0.34: The brothers are questioned about the turn of events.
  Fact 0.35: The younger brother, Anthony, tells police that he saw his brother Tommy push the electric heater into the tub.
  Fact 0.36: The two brothers are separated and put into foster care.
  Fact 0.37: Twenty years later, Anthony reappears in Tommy's life.
  Fact 0.38: Tommy responds by shooting Anthony.
  Fact 0.39: Detectives Goren and Eames are brought in to investigate the murder.
  Fact 0.40: Rodgers tells Goren and Eames that the victim, Anthony, was dying from lymphoma.
  Fact 0.41: Over the years, Tommy (played by Sam Trammell) has been living a mysterious life.
  Fact 0.42: Tommy pretends that he is a graduate of Princeton University and takes on false identities.
  Fact 0.43: Tommy rents a house on Nantucket under the name Tyler Chisholm.
  Fact 0.44: The owner's daughter takes a liking to Tommy.
  Fact 0.45: The owner is suspicious and runs a background credit check on 'Tyler'.
  Fact 0.46: The credit check is reported to the detectives.
  Fact 0.47: Tyler Chisholm was one of the names noted when interviewing people at the Princeton Eating Club.
  Fact 0.48: The detectives travel to Nantucket, where they find Tommy and take him into custody.
  Fact 0.49: Back in New York, Eames questions the owner's daughter and asks if there was anything strange or out of the ordinary that she could recall.
  Fact 0.50: The owner's daughter tells Eames that she remembers Tommy throwing something into the water and staring at it.
  Fact 0.51: Goren questions Tommy and reveals that Anthony did not return to bring back old memories and haunt Tommy.
  Fact 0.52: Goren reveals that Anthony returned to make amends because of Anthony's imminent death.
  Fact 0.53: Episode 159, 'In Treatment', was directed by Jean de Segonzac.
  Fact 0.54: Episode 159, 'In Treatment', was written by Timothy J. Lea.
  Fact 0.55: Episode 159, 'In Treatment', first aired in the USA on May 10, 2009.
  Fact 0.56: Episode 159, 'In Treatment', aired on NBC on May 27, 2009.
  Fact 0.57: Episode 159, 'In Treatment', has production code 08010.
  Fact 0.58: Episode 159, 'In Treatment', had 3.14 million U.S. viewers.
  Fact 0.59: Detectives Nichols and Wheeler investigate the murder of a Wall Street executive who is murdered during a gala.
  Fact 0.60: Nichols believes that the Wall Street executive's company is more involved with the case than the company has admitted to the police.
  Fact 0.61: During the investigation, the detectives discover that news of a falling stock is tied to this murder.
  Fact 0.62: The falling stock plunged more after news of a fraud investigation.
  Fact 0.63: The investigation leads the detectives to a treatment clinic.
  Fact 0.64: Their prime suspect is under the care of a controlling psychiatrist (played by Dennis Boutsikaris).
  Fact 0.65: Episode 160, 'Faithfully', is season 5 episode 5.
  Fact 0.66: Episode 160, 'Faithfully', was directed by Jean de Segonzac.
  Fact 0.67: Episode 160, 'Faithfully', was written by Antoinette Stella.
  Fact 0.68: Episode 160, 'Faithfully', first aired in the USA on May 17, 2009.
  Fact 0.69: Episode 160, 'Faithfully', aired on NBC on June 29, 2009.
  Fact 0.70: Episode 160, 'Faithfully', has production code 08001.
  Fact 0.71: Episode 160, 'Faithfully', had 3.70 million U.S. viewers.
  Fact 0.72: A devout celebrity doctor is murdered.
  Fact 0.73: Goren and Eames enter the unexpectedly steamy world behind the pulpit.
  Fact 0.74: Episode 161, 'Astoria Helen', is season 6 episode 6.
  Fact 0.75: Episode 161, 'Astoria Helen', was directed by Norberto Barba.
  Fact 0.76: Episode 161, 'Astoria Helen', was written by Timothy J. Lea.
  Fact 0.77: Episode 161, 'Astoria Helen', first aired in the USA on May 31, 2009.
  Fact 0.78: Episode 161, 'Astoria Helen', aired on NBC on July 6, 2009.
  Fact 0.79: Episode 161, 'Astoria Helen', has production code 08004.
  Fact 0.80: Episode 161, 'Astoria Helen', had 3.97 million U.S. viewers.
  Fact 0.81: A charming con man named Joe Gallagher (played by Creighton James) targets a lonely, single mother named Helen Bramer (played by Arija Bareikis).
  Fact 0.82: Joe Gallagher targets Helen Bramer to try to hit an armored truck carrying millions of dollars.
  Fact 0.83: Helen Bramer worked for the company of the armored truck.
  Fact 0.84: Detectives Nichols and Wheeler investigate when one of the con man's partners dies weeks later in a bomb blast.
  Fact 0.85: Helen Bramer and Joe Gallagher become the prime suspects when a van owner named Frank Stroup (played by Domenick Lombardozzi) is ripped off and later shot.
  Fact 0.86: The detectives later learn that Helen Bramer and Joe Gallagher are not the prime suspects when Helen Bramer's son Kevin gets abducted by Frank Stroup.
  Fact 0.87: To rescue the boy, Detective Nichols has to put himself in the middle of a hostage situation.
  Fact 0.88: Episode 162, 'Folie a Deux', is season 7 episode 7.
  Fact 0.89: Episode 162, 'Folie a Deux', was directed by David Manson.
  Fact 0.90: Episode 162, 'Folie a Deux', was written by Michael S. Chernuchin.
  Fact 0.91: Episode 162, 'Folie a Deux', first aired in the USA on June 7, 2009.
  Fact 0.92: Episode 162, 'Folie a Deux', aired on NBC on July 13, 2009.
  Fact 0.93: Episode 162, 'Folie a Deux', has production code 08003.
  Fact 0.94: Episode 162, 'Folie a Deux', had 4.01 million U.S. viewers.
  Fact 0.95: Detectives Goren and Eames investigate when a couple's 2-year-old daughter mysteriously disappears from her room during a robbery at the hotel where her parents dined.
  Fact 0.96: The couple is financially supported by a family member (played by Lynn Redgrave), who is also dying of a heart condition.
  Fact 0.97: Glass fragments and a stolen key-card become substantial evidence that leads the detectives to the robber, although there is no child with him.
  Fact 0.98: Goren and Eames receive a ransom call.
  Fact 0.99: They learn that someone relatively close to the family was taking advantage of the crime, attempting to win money in the process.
  Fact 0.100: The detectives find out the parents have been giving a false description.
  Fact 0.101: There never was a child at the hotel.
  Fact 0.102: The unstable mother (played by Piper Perabo) has been delusional about the months-ago accidental death of her daughter.
  Fact 0.103: The husband (played by Luke Kirby) exploits his wife's condition to continue receiving financial support from his rich but childless aunt.
  Fact 0.104: The episode is partially inspired by the Madeleine McCann and Caylee Anthony cases.
  Fact 0.105: Episode 163, 'The Glory That Was ...', is season 8 episode 8.
  Fact 0.106: Episode 163, 'The Glory That Was ...', was directed by Norberto Barba.
  Fact 0.107: Episode 163, 'The Glory That Was ...', was written by Robert Nathan.
  Fact 0.108: Episode 163, 'The Glory That Was ...', first aired in the USA on June 14, 2009.
  Fact 0.109: Episode 163, 'The Glory That Was ...', aired on NBC on July 20, 2009.
  Fact 0.110: Episode 163, 'The Glory That Was ...', has production code 08002.
  Fact 0.111: Episode 163, 'The Glory That Was ...', had 4.14 million U.S. viewers.
  Fact 0.112: What should have been a simple meeting turns to murder.
  Fact 0.113: Detectives Wheeler and Nichols question an embassy, a security company, the victim's relatives, and how it all connects to the Olympic Site Selection Committee.
  Fact 0.114: Episode 163, 'The Glory That Was ...', is omitted in the DVD release of season 8.
  Fact 0.115: Episode 164, 'Family Values', is season 9 episode 9.
  Fact 0.116: Episode 164, 'Family Values', was directed by Jean de Segonzac.
  Fact 0.117: Episode 164, 'Family Values', has a teleplay by Walon Green.
  Fact 0.118: Episode 164, 'Family Values', has a story by Walon Green and Antoinette Stella.
  Fact 0.119: Episode 164, 'Family Values', first aired in the USA on June 21, 2009.
  Fact 0.120: Episode 164, 'Family Values', aired on NBC on August 3, 2009.
  Fact 0.121: Episode 164, 'Family Values', has production code 08015.
  Fact 0.122: Episode 164, 'Family Values', had 3.44 million U.S. viewers.
  Fact 0.123: When a flier from a local Catholic high school drama production connects three murders, Detectives Goren and Eames are back on the case.
  Fact 0.124: Goren and Eames want to understand the psychology of a religious fanatic before he claims another victim.
  Fact 0.125: Episode 165, 'Salome in Manhattan', is season 10 episode 10.
  Fact 0.126: Episode 165 is also listed under the title 'Salome'.
  Fact 0.127: Episode 165, 'Salome in Manhattan', was directed by Steve Shill.
  Fact 0.128: Episode 165, 'Salome in Manhattan', was written by Andrew Lipsitz.
  Fact 0.129: Episode 165, 'Salome in Manhattan', first aired in the USA on June 28, 2009.
  Fact 0.130: Episode 165, 'Salome in Manhattan', aired on NBC on August 10, 2009.
  Fact 0.131: Episode 165, 'Salome in Manhattan', has production code 08006.
  Fact 0.132: Episode 165, 'Salome in Manhattan', has no U.S. viewer figure (N/A).
  Fact 0.133: A celebrity chef's star is on the rise as he plans the opening of a trendy restaurant with powerful partners.
  Fact 0.134: The chef's tabloid-friendly, gorgeous girlfriend and business partner is killed under mysterious circumstances.
  Fact 0.135: Detectives Nichols and Wheeler enter the seductive world of power and privilege.
  Fact 0.136: Detectives Nichols and Wheeler discover desperation and murder.
  Fact 0.137: The more the detectives learn about the victim and the men in her life, the more they learn about who the true killer is.
  Fact 0.138: Episode 166, 'Lady's Man', is season 11 episode 11.
  Fact 0.139: Episode 166, 'Lady's Man', was directed by Ken Girotti.
  Fact 0.140: Episode 166, 'Lady's Man', was written by Michael S. Chernuchin.
  Fact 0.141: Episode 166, 'Lady's Man', first aired in the USA on June 28, 2009.
  Fact 0.142: Episode 166, 'Lady's Man', aired on NBC on August 17, 2009.
  Fact 0.143: Episode 166, 'Lady's Man', has production code 08011.
  Fact 0.144: Episode 166, 'Lady's Man', has no U.S. viewer figure (N/A).
  Fact 0.145: Detectives Goren and Eames investigate the killing of a man who became famous for dodging a murder conviction because of a mishandled trial.
  Fact 0.146: The man spun his notoriety into a TV show but turned up dead on his birthday.
  Fact 0.147: Eames had worked the case of his first wife's murder 10 years earlier.
  Fact 0.148: The case also involves an ADA (played by Raul Esparza) who has proven a thorn in Eames' side more than once.
  Fact 0.149: Episode 167, 'Passion', is season 12 episode 12.
  Fact 0.150: Episode 167, 'Passion', was directed by Jonathan Herron.
  Fact 0.151: Episode 167, 'Passion', was written by Michael S. Chernuchin.
  Fact 0.152: Episode 167, 'Passion', first aired in the USA on July 12, 2009.
  Fact 0.153: Episode 167, 'Passion', aired on NBC on August 24, 2009.
  Fact 0.154: Episode 167, 'Passion', has production code 08012.
  Fact 0.155: Episode 167, 'Passion', had 3.47 million U.S. viewers.
  Fact 0.156: Egocentric poet Jacob Garrety (played by Will Chase) would do anything to keep his poetry journal, 'The Village Quarterly', afloat.
  Fact 0.157: Foundation president Don McCallum announces he is cutting funding to the journal.
  Fact 0.158: Jacob appeals to his assistant and lover Lauren to use her sexuality to change Don McCallum's mind.
  Fact 0.159: Lauren reluctantly agrees to use her sexuality to change Don McCallum's mind.
  Fact 0.160: While Jacob enjoys the advances of arts patron Sandra Dunbar (played by Sarah Rafferty) at a poetry reading, Lauren carries out Jacob's wish.
  Fact 0.161: Lauren winds up dead on the street.
  Fact 0.162: Detectives Nichols and Wheeler discover the deadly passion that exists behind the arts.
  Fact 0.163: Episode 168, 'All In', is season 13 episode 13.
  Fact 0.164: Episode 168, 'All In', was directed by David Manson.
  Fact 0.165: Episode 168, 'All In', has a teleplay by Pamela Wechsler, Antoinette Stella, and Walon Green.
  Fact 0.166: Episode 168, 'All In', has a story by Pamela Wechsler.
  Fact 0.167: Episode 168, 'All In', first aired in the USA on July 19, 2009.
  Fact 0.168: Episode 168, 'All In', aired on NBC on August 31, 2009.
  Fact 0.169: Episode 168, 'All In', has production code 08013.
  Fact 0.170: Episode 168, 'All In', had 4.14 million U.S. viewers.
  Fact 0.171: When poker genius Josh Snow (played by Aaron Stanford) loses $80,000 in a card game, backer and bookie Lou Cardinale (played by Boris McGiver) forces Josh Snow into collections to work off the losses.
  Fact 0.172: Lou Cardinale gives Josh Snow a .38 and a box of blanks to extract gambling debts.
  Fact 0.173: Lou Cardinale sends along his mistress, Angela (played by Aleksa Palladino), to keep an eye on the money.
  Fact 0.174: When Josh Snow first collects from a guy in the local neighborhood, he shoots a blank at him.
  Fact 0.175: The guy gave Josh Snow twenty thousand dollars.
  Fact 0.176: Josh Snow then collects from Kip McGonagle (played by Robert Leeshock).
  Fact 0.177: Josh Snow fires the gun expecting a blank, but a real bullet kills Kip McGonagle in the street.
  Fact 0.178: Detectives Goren and Eames know Josh Snow from a former case.
  Fact 0.179: The former case is identical in historical plot elements to this episode but has a different actor and character name, from season five's 'Cruise to Nowhere'.
  Fact 0.180: Goren and Eames enter an elaborate game where they must join in the play, or be played.
  Fact 0.181: Episode 169, 'Major Case', is season 14 episode 14.
  Fact 0.182: Episode 169, 'Major Case', was directed by Chris Zalla.
  Fact 0.183: Episode 169, 'Major Case', was written by Andrew Lipsitz.
  Fact 0.184: Episode 169, 'Major Case', first aired in the USA on July 26, 2009.
  Fact 0.185: Episode 169, 'Major Case', aired on NBC on August 31, 2009.
  Fact 0.186: Episode 169, 'Major Case', has production code 08014.
  Fact 0.187: Episode 169, 'Major Case', had 4.63 million U.S. viewers.
  Fact 0.188: A drug dealer is killed the night before she plans to leave town to live on her cousin's farm.
  Fact 0.189: After Detective Megan Wheeler goes into labor, Detective Eames pairs up with Detective Nichols to investigate and find the girl's killer.
  Fact 0.190: Nichols suspects the girl's killer is an old friend (played by Dylan Baker) who works in the medical examiner's office.
  Fact 0.191: Nichols does all he can to prove that the old friend killed the victim, but it could cost Nichols his job in the process.
  Fact 0.192: Episode 169, 'Major Case', is the last episode to feature Julianne Nicholson as Detective Megan Wheeler.
  Fact 0.193: Detective Megan Wheeler is replaced by Kathryn Erbe (Detective Alexandra Eames) for the remainder of season eight.
  Fact 0.194: As of season nine, Detective Megan Wheeler is replaced by Saffron Burrows (Detective Serena Stevens).
  Fact 0.195: Episode 170, 'Alpha Dog', is season 15 episode 15.
  Fact 0.196: Episode 170, 'Alpha Dog', was directed by Norberto Barba.
  Fact 0.197: Episode 170, 'Alpha Dog', was written by Walon Green.
  Fact 0.198: Episode 170, 'Alpha Dog', first aired in the USA on August 2, 2009.
  Fact 0.199: Episode 170, 'Alpha Dog', aired on NBC on September 7, 2009.
  Fact 0.200: Episode 170, 'Alpha Dog', has production code 08007.
  Fact 0.201: Episode 170, 'Alpha Dog', had 4.23 million U.S. viewers.
  Fact 0.202: A hunky posterboy with a million-dollar torso has what others crave: sex appeal.
  Fact 0.203: When the posterboy shows up dead after a night of sex and drugs with an elusive woman, detectives Goren and Eames uncover the sexual paranoia behind the murder.
  Fact 0.204: Episode 171, 'Revolution', is season 16 episode 16.
  Fact 0.205: Episode 171, 'Revolution', was directed by John David Coles.
  Fact 0.206: Episode 171, 'Revolution', was written by Michael S. Chernuchin.
  Fact 0.207: Episode 171, 'Revolution', first aired in the USA on August 9, 2009.
  Fact 0.208: Episode 171, 'Revolution', aired on NBC on September 7, 2009.
  Fact 0.209: Episode 171, 'Revolution', has production code 08016.
  Fact 0.210: Episode 171, 'Revolution', had 4.83 million U.S. viewers.
  Fact 0.211: A revolutionary plans the kidnapping of a powerful banking executive.
  Fact 0.212: The heist goes wrong and the banking executive is killed.
  Fact 0.213: While probing the murder, Nichols and Eames must also prevent a terrorist campaign.
  Fact 0.214: After Episode 171, 'Revolution', Ed Zuckerman and Michael S. Chernuchin leave the show as executive producers.
  Fact 0.215: Ed Zuckerman returned to Law & Order as its executive producer.
  Fact 0.216: Michael S. Chernuchin returned to Law & Order as its co-executive producer.
  Fact 0.217: Walon Green takes over as executive producer and show runner for all episodes.

Retrieved items:
<item 1>
Law & Order: Criminal Intent (season 8)
in season Title Directed by Written by Original air date Production code U.S. viewers ( millions ) 156 `` Playing Dead '' Michael Smith Antoinette Stella April
19 , 2009 ( 2009 - 04 - 19 ) ( USA ) May 6 , 2009 ( 2009 - 05 - 06 ) ( NBC ) 08009 4.57 Detectives Goren and Eames investigate the shooting of Stacy Hayes -
Fitzgerald and her boyfriend Rick Siebert , two drug addicts who are blackmailing Stacy 's stepfather , Neil Hayes - Fitzgerald ( Scott Cohen ) , a politician
running for mayor . Rick was killed in the shooting , but Stacy survived by playing dead for hours under his bleeding corpse until they were found by Stacy 's
mother , Josie . After returning home from the hospital , Stacy attempts to commit suicide . After seeing how she reacts when Neil is around , Goren asks Stacy
if she has been abused , but she denies it .
</item 1>

<item 2>
Law & Order: Criminal Intent (season 8)
Detectives Nichols and Wheeler discover the deadly passion that exists behind the arts . 168 13 `` All In '' David Manson Teleplay by : Pamela Wechsler ,
Antoinette Stella , & Walon Green Story by : Pamela Wechsler July 19 , 2009 ( 2009 - 07 - 19 ) ( USA ) August 31 , 2009 ( 2009 - 08 - 31 ) ( NBC ) 08013 4.14
When poker genius Josh Snow ( Aaron Stanford ) loses $80,000 in a card game , backer and bookie Lou Cardinale ( Boris McGiver ) forces him into collections to
work off the losses . Lou gives him a . 38 and a box of blanks to extract gambling debts , and sends along his mistress , Angela ( Aleksa Palladino ) , to keep
an eye on the money . When Josh first collects from a guy in the local neighborhood , he shoots a blank at him . The guy gave him twenty thousand dollars and
then he collects from Kip McGonagle ( Robert Leeshock ) .
</item 2>

<item 3>
Law & Order: Criminal Intent (season 8)
The owner is suspicious and runs a background credit check on `` Tyler . '' The credit check is reported to the detectives , as Tyler Chisholm was one of the
names noted when interviewing people at the Princeton Eating Club . They travel to Nantucket , where they find Tommy and take him into custody . Back in New
York , Eames questions the owner 's daughter and asks if there was anything strange or out of the ordinary that she could recall . She tells Eames that she
remembers Tommy throwing something into the water and staring at it . Goren then questions Tommy and reveals that Anthony did not return to bring back old
memories and haunt Tommy , but to make amends because of his imminent death . 159 `` In Treatment '' Jean de Segonzac Timothy J. Lea May 10 , 2009 ( 2009 - 05 -
10 ) ( USA ) May 27 , 2009 ( 2009 - 05 - 27 ) ( NBC ) 08010 3.14 Detectives Nichols and Wheeler investigate the murder of a Wall Street executive who is
murdered during a gala .
</item 3>

<item 4>
Law & Order: Criminal Intent (season 8)
There never was a child at the hotel . As they uncover a shocking conspiracy , Goren and Eames learn that the unstable mother ( Piper Perabo ) has been
delusional about the months - ago accidental death of her daughter , prompting her husband ( Luke Kirby ) to exploit her condition in order to continue
receiving financial support from his rich but childless aunt . Partially inspired by the Madeleine McCann and Caylee Anthony cases . 163 8 `` The Glory That Was
... '' Norberto Barba Robert Nathan June 14 , 2009 ( 2009 - 06 - 14 ) ( USA ) July 20 , 2009 ( 2009 - 07 - 20 ) ( NBC ) 08002 4.14 What should have been a
simple meeting turns to murder , leaving Detectives Wheeler and Nichols to question an embassy , a security company , the victim 's relatives , and how it all
connects to the Olympic Site Selection Committee . This episode is omitted in the DVD release of season 8 .
</item 4>

<item 5>
Law & Order: Criminal Intent (season 8)
Nichols believes that his company is more involved with the case than they have admitted to the police . During the investigation the detectives discover that
news of a falling stock , which plunged more after news of a fraud investigation , is tied to this murder . However , their investigation leads them to a
treatment clinic , where their prime suspect is under the care of a controlling psychiatrist ( Dennis Boutsikaris ) . 160 5 `` Faithfully '' Jean de Segonzac
Antoinette Stella May 17 , 2009 ( 2009 - 05 - 17 ) ( USA ) June 29 , 2009 ( 2009 - 06 - 29 ) ( NBC ) 08001 3.70 When a devout celebrity doctor is murdered ,
Goren and Eames enter the unexpectedly steamy world behind the pulpit .
</item 5>

<item 6>
Law & Order: Criminal Intent (season 8)
TV By the Numbers . Retrieved June 1 , 2011 . Jump up ^ Seidman , Robert ( August 11 , 2009 ) . `` Most Watched week ever for USA '' . TV By the Numbers .
Retrieved June 1 , 2011 . ( hide ) Law & Order : Criminal Intent Characters Police Alexandra Eames Mike Logan Zack Nichols Robert Goren G. Lynn Bishop Carolyn
Barek Megan Wheeler Captain James Deakins Captain Danny Ross Other characters Ron Carver Elizabeth Rodgers Seasons 5 6 7 8 9 10 Notable episodes `` One '' ``
The Good Doctor '' `` Suite Sorrow '' `` Graansha '' `` Happy Family '' `` Stress Position '' `` Weeping Willow '' `` 30 '' `` Amends '' `` Seeds '' ``
Untethered '' `` Senseless '' `` Purgatory '' `` Contract '' `` Assassin '' `` Last Rites '' `` Frame '' `` Rock Star '' `` Faithfully '' `` The Glory That Was
...
</item 6>

<item 7>
Law & Order: Criminal Intent (season 8)
It was developed by Wolf and René Balcer , who began working on the original Law & Order series during its first season . Law & Order : Criminal Intent is a
police procedural crime drama that follows a distinct division of the New York City Police Department : the Major Case Squad , and its investigations into high
- profile murder cases , such as those involving VIPs , local government officials and employees , the financial industry , and the art world . Unlike the other
series in the Law & Order franchise , Law & Order : Criminal Intent gives significant attention to the actions and motives of the criminals , rather than
primarily focusing on the police investigation and trial prosecution . Episodes do not usually contain trials , and often end in confessions rather than plea
bargains or verdicts . Pier 62 , at Chelsea Piers , Manhattan contains the set used to depict One Police Plaza , the real headquarters of the NYPD . USA Network
made a sixteen - episode order for season eight on May 22 , 2008 , down from the twenty - two episodes of season seven .
</item 7>

<item 8>
Law & Order: Criminal Intent (season 8)
Eames had worked the case of his first wife 's murder 10 years earlier . The case also involves an ADA ( Raul Esparza ) who has proven a thorn in Eames ' side
more than once . 167 12 `` Passion '' Jonathan Herron Michael S. Chernuchin July 12 , 2009 ( 2009 - 07 - 12 ) ( USA ) August 24 , 2009 ( 2009 - 08 - 24 ) ( NBC
) 08012 3.47 Egocentric poet Jacob Garrety ( Will Chase ) would do anything to keep his poetry journal , `` The Village Quarterly '' , afloat . When foundation
president Don McCallum shows up and announces he is cutting funding to the journal , Jacob appeals to assistant and lover Lauren to use her sexuality to change
Don 's mind . Though reluctant , she agrees . While Jacob enjoys the advances of arts patron Sandra Dunbar ( Sarah Rafferty ) at a poetry reading , Lauren
carries out Jacob 's wish , and winds up dead on the street . Detectives Nichols and Wheeler discover the deadly passion that exists behind the arts .
</item 8>

<item 9>
Law & Order: Criminal Intent (season 8)
158 `` Identity Crisis '' Michael Smith Pamela Wechsler May 3 , 2009 ( 2009 - 05 - 03 ) ( USA ) May 20 , 2009 ( 2009 - 05 - 20 ) ( NBC ) 08005 3.14 Two young
brothers live with their schizophrenic mother , who dies in the bathtub by electrocution . They are questioned about the turn of events , and the younger
brother Anthony tells police that he saw his brother Tommy push the electric heater into the tub . The two are subsequently separated and put into foster care .
Twenty years later , Anthony reappears in Tommy 's life , and Tommy responds by shooting him . Goren and Eames are brought in to investigate the murder , and
Rodgers tells them that the victim , Anthony , was dying from lymphoma . Meanwhile , over the years Tommy ( Sam Trammell ) has been living a mysterious life ,
pretending that he is a graduate of Princeton University and taking on false identities . He rents a house on Nantucket under the name Tyler Chisholm , and the
owner 's daughter takes a liking to him .
</item 9>

<item 10>
Law & Order: Criminal Intent (season 8)
161 6 `` Astoria Helen '' Norberto Barba Timothy J. Lea May 31 , 2009 ( 2009 - 05 - 31 ) ( USA ) July 6 , 2009 ( 2009 - 07 - 06 ) ( NBC ) 08004 3.97 A charming
con man named Joe Gallagher ( Creighton James ) targets a lonely , single mother named Helen Bramer ( Arija Bareikis ) to try to hit an armored truck carrying
millions of dollars , Bramer worked for the company of the armored truck . Detectives Nichols and Wheeler investigate when one of the con man 's partners dies
weeks later in a bomb blast . Bramer and Gallagher become the prime suspects in the case when a van owner named Frank Stroup ( Domenick Lombardozzi ) is ripped
off and later shot . But the detectives later learn that Bramer and Gallagher are n't the prime suspects when Bramer 's son Kevin gets abducted by Frank Stroup
, and to rescue the boy , Detective Nichols has to put himself in the middle of a hostage situation .
</item 10>

<item 11>
Law & Order: Criminal Intent (season 8)
Jump up ^ Battaglio , Stephen ( March 12 , 2009 ) . `` Summer TV Shows on NBC : Criminal Intent Is Back ; The Philanthropist Arrives '' . TV Guide . Retrieved
April 26 , 2009 . Jump up ^ `` Law & Order : Criminal Intent Season 8 '' . iTunes Store . Retrieved March 2 , 2009 . Jump up ^ `` Law & Order : Criminal Intent
: Video on Demand '' . Amazon.com . Retrieved March 2 , 2009 . Jump up ^ Bellafante , Ginia ( April 24 , 2009 ) . `` Back on the Beat , With a High Q Rating ''
. New York Times . p . C25 . Retrieved April 27 , 2009 . Jump up ^ Lowry , Brian ( April 21 , 2009 ) . `` Law & Order : Criminal Intent Review '' . Variety .
Retrieved April 27 , 2009 . Jump up ^ Bierly , Mandi ( April 27 , 2009 ) .
</item 11>

<item 12>
Law & Order: Criminal Intent (season 8)
Law & Order : Criminal Intent ( season 8 ) - wikipedia Law & Order : Criminal Intent ( season 8 ) Jump to : navigation , search Law & Order : Criminal Intent (
season 8 ) Season 8 U.S. DVD cover Country of origin United States No. of episodes 16 Release Original network USA Network Original release April 19 ( 2009 - 04
- 19 ) -- August 9 , 2009 ( 2009 - 08 - 09 ) Season chronology ← Previous Season 7 Next → Season 9 List of Law & Order : Criminal Intent episodes The eighth
season of Law & Order : Criminal Intent premiered on the USA Network in the United States on April 19 , 2009 . It consisted of sixteen episodes , and concluded
on August 9 , 2009 . The day following each episode 's broadcast on television , they are made available to purchase and download from the iTunes Store . Law &
Order : Criminal Intent is an American police procedural television series set and filmed in New York City .
</item 12>

<item 13>
Law & Order: Criminal Intent (season 8)
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 13>

<item 14>
Law & Order: Criminal Intent (season 8)
Goren discovers that Stacy and her family moved to Switzerland for a year when she was in high school , and realizes that Stacy 's younger sister Sophie is
actually her daughter by Neil . While questioning Neil and his mother , Camille ( Kathy Baker ) , it is revealed that she had Rick killed because he was
threatening to expose Neil 's family scandal , thwarting his mayoral bid . 157 `` Rock Star '' Bill D'Elia Ed Zuckerman April 26 , 2009 ( 2009 - 04 - 26 ) ( USA
) May 13 , 2009 ( 2009 - 05 - 13 ) ( NBC ) 08008 4.10 Detective Wheeler and her new partner , Detective Zack Nichols , investigate the stabbing of an artist ,
who was found in a neighborhood rife with ethnic tensions .
</item 14>

<item 15>
Law & Order: Criminal Intent (season 8)
The Hollywood Reporter . Retrieved April 26 , 2009 . ^ Jump up to : Adalian , Josef ( September 6 , 2000 ) . `` NBC builds case for 3rd ' Law ' skein '' .
Variety . Retrieved April 26 , 2009 . Jump up ^ Weisman , Jon ( October 15 , 2008 ) . `` Dick Wolf '' . Variety . Retrieved April 26 , 2009 . Jump up ^ Adalian
, Josef ( November 6 , 2000 ) . `` Studios USA reups veteran showrunner '' . Variety . Retrieved April 26 , 2009 . Jump up ^ Tucker , Ken ( December 14 , 2001 )
. `` ' Order ' Patrol '' . Entertainment Weekly . Retrieved April 26 , 2009 . Jump up ^ `` Law & Order : Criminal Intent -- Synopsis '' . Variety . Archived
from the original on May 13 , 2009 . Retrieved April 26 , 2009 .
</item 15>

<item 16>
Law & Order: Criminal Intent (season 8)
Yet his world is upended when his tabloid - friendly , gorgeous girlfriend and business partner is killed under mysterious circumstances . Detectives Nichols
and Wheeler enter the seductive world of power and privilege and discover desperation and murder , but the more they learn about the victim and the men in her
life , the more they learn about who the true killer is . 166 11 `` Lady 's Man '' Ken Girotti Michael S. Chernuchin June 28 , 2009 ( 2009 - 06 - 28 ) ( USA )
August 17 , 2009 ( 2009 - 08 - 17 ) ( NBC ) 08011 N / A Detectives Goren and Eames are back on the case to investigate the killing of a man who became famous
for dodging a murder conviction because of a mishandled trial . The man spun his notoriety into a TV show but turned up dead on his birthday . Eames had worked
the case of his first wife 's murder 10 years earlier .
</item 16>

<item 17>
Law & Order: Criminal Intent (season 8)
.. '' `` Family Values '' `` Major Case '' `` Revolution '' `` Loyalty '' `` To the Boy in the Blue Knit Cap '' See also Episodes Cast Video game Law & Order
franchise Retrieved from `` https://en.wikipedia.org/w/index.php?title=Law_%26_Order:_Criminal_Intent_(season_8)&oldid=815988037 '' Categories : Law & Order :
Criminal Intent episodes 2009 American television seasons Hidden categories : Pages using citations with accessdate and no URL CS1 maint : Unfit url All
articles with dead external links Articles with dead external links from December 2017 Articles with permanently dead external links Pages using deprecated
image syntax Infobox television season articles that use the season name parameter Talk Contents About Wikipedia Wikiquote Français Italiano Nederlands
Srpskohrvatski / српскохрватски Edit links This page was last edited on 18 December 2017 , at 14 : 29 . Text is available under the Creative Commons Attribution
- ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy .
</item 17>

<item 18>
Law & Order: Criminal Intent (season 8)
He fires the gun expecting a blank , but a real bullet kills Kip in the street . Detectives Goren and Eames , who know Snow from a former case ( identical
historical plot elements , but different actor and character 's name , from season five 's `` Cruise to Nowhere '' ) , enter an elaborate game where they must
join in the play , or be played . 169 14 `` Major Case '' Chris Zalla Andrew Lipsitz July 26 , 2009 ( 2009 - 07 - 26 ) ( USA ) August 31 , 2009 ( 2009 - 08 - 31
) ( NBC ) 08014 4.63 A drug dealer is killed the night before she plans to leave town to live on her cousin 's farm . After Wheeler goes into labor , Eames
pairs up with Nichols to investigate and find the girl 's killer . But when Nichols suspects the girl 's killer is an old friend ( Dylan Baker ) who works in
the medical examiner 's office , Nichols does all he can to prove that he killed the victim , but it could cost Nichols his job in the process .
</item 18>

<item 19>
Law & Order: Criminal Intent (season 8)
162 7 `` Folie à Deux '' David Manson Michael S. Chernuchin June 7 , 2009 ( 2009 - 06 - 07 ) ( USA ) July 13 , 2009 ( 2009 - 07 - 13 ) ( NBC ) 08003 4.01
Detectives Goren and Eames investigate when a couple 's 2 - year - old daughter mysteriously disappears from her room during a robbery at the hotel , where her
parents dined . They learn that a family member ( Lynn Redgrave ) is financially supporting the couple , while also dying of a heart condition . Glass fragments
and a stolen key - card become substantial evidence which leads them to the robber , although there is no child with him . Further investigation leads Goren and
Eames to receive a ransom call . However , they learn that someone relatively close to the family was taking advantage of the crime , attempting to win money
over in the process . The detectives find out the parents have been giving a false description . There never was a child at the hotel .
</item 19>

<item 20>
Law & Order: Criminal Intent (season 8)
This episode is omitted in the DVD release of season 8 . 164 9 `` Family Values '' Jean de Segonzac Teleplay by : Walon Green Story by : Walon Green &
Antoinette Stella June 21 , 2009 ( 2009 - 06 - 21 ) ( USA ) August 3 , 2009 ( 2009 - 08 - 03 ) ( NBC ) 08015 3.44 When a flier from a local Catholic high school
drama production connects three murders , Detectives Goren and Eames are back on the case to understand the psychology of a religious fanatic before he claims
another victim . 165 10 `` Salome in Manhattan '' `` Salome '' Steve Shill Andrew Lipsitz June 28 , 2009 ( 2009 - 06 - 28 ) ( USA ) August 10 , 2009 ( 2009 - 08
- 10 ) ( NBC ) 08006 N / A A celebrity chef 's star is on the rise as he plans the opening of a trendy restaurant with powerful partners .
</item 20>
=== END ITEM id=f7225933678c1a1d ===

=== ITEM id=8afdae27454e86df ===
Gold sentences and facts:
Sentence 0:  After some time spent in general practice, he became a Lecturer, Senior Lecturer and Principal Lecturer in animal behaviour at De Montfort University, and subsequently the University of Lincoln, where he has been Head of the Department of Biological Sciences.
  Fact 0.0: He spent some time in general practice.
  Fact 0.1: He became a Lecturer in animal behaviour at De Montfort University.
  Fact 0.2: He became a Senior Lecturer in animal behaviour at De Montfort University.
  Fact 0.3: He became a Principal Lecturer in animal behaviour at De Montfort University.
  Fact 0.4: He subsequently moved to the University of Lincoln.
  Fact 0.5: He has been Head of the Department of Biological Sciences at the University of Lincoln.
Sentence 1:  Individuals who have earned a Doctor of Philosophy degree may, in most jurisdictions, use the title of "Doctor" (often abbreviated "Dr") or, in non-English speaking countries, variants such as "Dr. phil."
  Fact 1.0: People who have earned a Doctor of Philosophy degree may, in most jurisdictions, use the title 'Doctor'.
  Fact 1.1: The title 'Doctor' is often abbreviated 'Dr'.
  Fact 1.2: In non-English speaking countries, people with a Doctor of Philosophy degree may use variants such as 'Dr. phil.'

Retrieved items:
<item 1>
Steven K. Galson
Steven Kenneth Galson (born 1956) is an American public health physician.

 He is currently Senior Vice President for Global Regulatory Affairs at Amgen, the S. California-based innovative global biopharmaceutical company.

 He is also Professor-at-Large at the Keck Graduate Institute for Applied Life Sciences in Clarmont, California.

 He is a retired rear admiral in the United States Public Health Service Commissioned Corps and public health administrator who served as the acting Surgeon
General of the United States from October 1, 2007 – October 1, 2009.

 He served concurrently as acting Assistant Secretary for Health from January 22, 2009 to June 25, 2009, and as the Deputy Director and Director of the Center
for Drug Evaluation and Research (CDER) at the Food and Drug Administration from 2001 to 2007.

 As the Acting Surgeon General, he was the commander of the United States Public Health Service Commissioned Corps and, while serving as the Assistant Secretary
for Health, was the operational head of the Public Health Service.
</item 1>

<item 2>
Wale Adebanwi
Professor Wale Adebanwi, (born 1969), is a Nigerian - born first Black African Rhodes Professor at Oxford University
</item 2>

<item 3>
Antje Boetius
Antje Boetius (born 5 March 1967) is a German marine biologist presently serving as professor of geomicrobiology at the Max Planck Institute for Marine
Microbiology, University of Bremen.

 She received the Gottfried Wilhelm Leibniz Prize, with 2.5 million euros in funding, in March 2009 for her study of sea bed microorganisms that affect the
global climate.

 She was the first person to describe anaerobic oxidation of methane, and believes the Earth's earliest life forms may have subsisted on methane in the absence
of molecular oxygen (instead reducing oxygen-containing compounds such as nitrate or sulfate).

 She has also suggested such life forms may be able to reduce the rate of climate change in future.
</item 3>

<item 4>
Dean of Guildford
The Dean of Guildford is the head ("primus inter pares" – first among equals) and chair of the chapter of canons, the ruling body of Guildford Cathedral.

 The dean and chapter are based at the "Cathedral Church of the Holy Spirit" in Guildford.

 The cathedral is the mother church of the Diocese of Guildford and seat of the Bishop of Guildford.

 The current dean is Dianna Gwilliams, who was installed on 15 September 2013.
</item 4>

<item 5>
Animal Demography Unit
The Animal Demography Unit (ADU) is a formally recognized research unit of the University of Cape Town (UCT) located within the Department of Biological
Sciences of UCT.

 (The Department of Biological Sciences was formed from the merger of the Department of Botany and the Department of Zoology at the start of the 2013 academic
year).

 The Animal Demography Unit, popularly known as the ADU, was responsible for the management of the First and Second Southern African Bird Atlas Projects SABAP1
and SABAP2.

 The unit has submitted over eight million georeferenced biodiversity records to GBIF.
</item 5>

<item 6>
Lincoln University College, Malaysia
Lincoln University College, Petaling Jaya, Malaysia, was founded in the year in 2002 as Lincoln College and in 2011 Lincoln College was upgraded to Lincoln
University College.

 Lincoln University College is a private institution that provides higher education, approved by the Malaysian Qualifications Agency (MQA, National
Accreditation Board) and the Ministry of Higher Education.

 Situated in the cosmopolitan town of Petaling Jaya, the university college is close to the capital city, Kuala Lumpur.
</item 6>

<item 7>
Dean of Chelmsford
The Dean of Chelmsford is the head ("primus inter pares" – first among equals) and chair of the Cathedral Chapter, the governing body of Chelmsford Cathedral,
the Cathedral Church of St Mary the Virgin, St Peter and St Cedd.

 Before 2000 the post was designated as a provost, which was then the equivalent of a dean at most English cathedrals.

 The cathedral is the mother church of the Diocese of Chelmsford and seat of the Bishop of Chelmsford.

 The Dean of Chelmsford is also responsible for the Chapel of St Peter-on-the-Wall at Bradwell-on-Sea, founded by St Cedd, among the oldest church buildings in
regular use in England.
</item 7>

<item 8>
Lincoln Cathedral
Lincoln Cathedral or the Cathedral Church of the Blessed Virgin Mary of Lincoln, and sometimes St. Mary's Cathedral in Lincoln, England is the seat of the
Anglican bishop.

 Building commenced in 1088 and continued in several phases throughout the medieval period.

 It was the tallest building in the world for 238 years (1311–1549), and the first building to hold that title after the Great Pyramid of Giza.

 The central spire collapsed in 1549 and was not rebuilt.

 The cathedral is the third largest in Britain (in floor area) after St Paul's and York Minster, being 484 by .

 It is highly regarded by architectural scholars; the eminent Victorian writer John Ruskin declared: "I have always held... that the cathedral of Lincoln is out
and out the most precious piece of architecture in the British Isles and roughly speaking worth any two other cathedrals we have."
</item 8>

<item 9>
Paul Burbridge
John Paul Burbridge was the Dean of Norwich in the latter part of the 20th century (1983-1995).

 Born on 21 May 1932, he was educated at The King's School, Canterbury and King's College, Cambridge, New College, Oxford, and Wells Theological College.

 After National Service with the Royal Artillery, he was ordained to a curacy at Eastbourne Parish Church in 1959.

 In 1962 he was appointed vicar choral and chamberlain at York Minster.

 He was appointed residentiary canon precentor at York Minster in 1966.

 In 1976 he was appointed Archdeacon of Richmond and canon residentiary at Ripon Cathedral, a post he held until his appointment as Dean of Norwich in 1983
(F.S.A).
</item 9>

<item 10>
Richard F. Wilson
Richard F. Wilson was selected to be Illinois Wesleyan University's 18th President on April 6, 2004 and took office on July 1, 2004.

 He was inaugurated on April 9, 2005.

 He had spent the previous 26 years at the University of Illinois at Urbana-Champaign, leaving as associate chancellor for development and vice president of the
University of Illinois Foundation.

 Mr. Wilson is a Ph.D. graduate of the University of Michigan.

 Wilson announced his intended retirement from Illinois Wesleyan, to take place around June 2015 or whenever a successor is named and transitioned.
</item 10>

<item 11>
Ekhard Salje
Ekhard Karl Hermann Salje, FRS (born 1946) is Professor of Mineralogy and Petrology and former Head of the Department of Earth Sciences, Cambridge University.
</item 11>

<item 12>
William D. Steers
Dr. William D. Steers, August 19, 1955 – April 10, 2015, was a Paul Mellon professor and Chair of the Department of Urology at the School of Medicine of the
University of Virginia.

 Dr. Steers is past President of the American Board of Urology (ABU) and Editor of the "Journal of Urology".

 In 2003, the University of Virginia awarded Dr. Steers the Hovey Dabney Professorship.

 In 2004 Dr. Steers initiated the Charlottesville Men’s Four Miler road race in Virginia to raise funds for men’s health.

 Dr. Steers was a viticulturist aficionado, he co-owned Well Hung Vineyard in Charlottesville.

 He also authored YOURometer an iPhone app.

 used to record urological related symptoms.
</item 12>

<item 13>
William McGinnis
William "Bill" McGinnis, Ph.D. is a molecular biologist and professor of biology at the University of California San Diego.

 At UC San Diego he has also served as the Chairman of the Department of Biology from July 1998 - June 1999, as Associate Dean of the Division of Natural
Sciences from July 1, 1999 - June 2000, and as Interim Dean of the newly established Division of Biological Sciences from July 1, 2000 - February 1, 2001.

 Dr. McGinnis was appointed Dean of the Divisional Biological Sciences on July 1, 2013
</item 13>

<item 14>
Duncan Haldane
Frederick Duncan Michael Haldane {'1': ", '2': ", '3': ", '4': "} (born 14 September 1951), known as F. Duncan Haldane, is a British born physicist who is
Eugene Higgins Professor of Physics at the physics department of Princeton University, and a Distinguished Visiting Research Chair at Perimeter Institute for
Theoretical Physics.

 He won the 2016 Nobel Prize in Physics with David J. Thouless and John Michael Kosterlitz.
</item 14>

<item 15>
David M. Sever
David M. Sever is an American herpetologist, histologist, anatomist and reproductive biologist.

 He has been a professor and department head in the Department of Biological Sciences at Southeastern Louisiana University since 2004, and held the Kenneth
Dyson Endowed Professorship in Biological Sciences from 2012 to 2015.

 He is well known for over 30 years of research on the secondary sexual characteristics of salamanders and more generally on comparative histoanatomy of the
urogenital systems of vertebrates.

 and was recognized as the 2013 Distinguished Herpetologist of the Year by the Herpetologists' League.
</item 15>

<item 16>
Daniel Mills (biologist)
Daniel Simon Mills, FRCVS (born 21 Aug 1966) is an English biologist and the UK's first Professor of Veterinary Behavioural Medicine based at the University of
Lincoln, United Kingdom.

 He attended St Edmund's College, Ware before studying at the University of Bristol where he received his BVSc degree and completed his Ph.D. degree in animal
behaviour from De Montfort University.

 After some time spent in general practice, he became a Lecturer, Senior Lecturer and Principal Lecturer in animal behaviour at De Montfort University, and
subsequently the University of Lincoln, where he has been Head of the Department of Biological Sciences.

 His research has focused on the assessment of emotion in companion animals and the use of semiochemicals to manage their problem behaviour (pheromonatherapy).
</item 16>

<item 17>
Umesh Varshney
Umesh Varshney (born 1957) is an Indian molecular biologist, academician and the head of the "Prof.Umesh Varshney's Lab" at the Indian Institute of Science,
Bengaluru.

 He is a J. C. Bose National Fellow of the Department of Science and Technology and is known for his studies on protein synthesis and DNA repair in "Escherichia
coli" and Mycobacterium tuberculosis.

 An elected fellow of the Indian Academy of Sciences, Indian National Science Academy and the National Academy of Sciences (India), he is also a recipient of
the National Bioscience Award for Career Development of the Government of India.

 The Council of Scientific and Industrial Research, the apex agency of the Government of India for scientific research, awarded him the Shanti Swarup Bhatnagar
Prize for Science and Technology, one of the highest Indian science awards, in 2001, and then in 2014 with the G. N. Ramachandran Gold Medal for Excellence in
Biological Sciences & Technology for his contributions to biological sciences.
</item 17>

<item 18>
Wallace L. W. Sargent
Sargent was born in Elsham, North Lincolnshire, the son of a gardener and a housecleaner, and grew up in Winterton, Lincolnshire.

 Sargent was the first person in his family to attend high school, and the first student from his high school to ever attend college.

 He received his bachelor's degree from the University of Manchester in 1956, and his Ph.D. in 1959 from the same institution.
</item 18>

<item 19>
Alan Kamil
Alan C. "Al" Kamil is an American experimental psychologist.

 He is the Director, School of Biological Sciences and George Holmes Professor of Biological Sciences and Psychology at the University of Nebraska, Lincoln.

 Kamil's work focusses on the evolution of memory and adaptive specializations of learning in many animal species, especially the Clark's nutcracker and other
birds.

 Kamil has published peer reviewed articles on both theoretical aspects of comparative psychology and animal cognition, and on empirical studies of animal
learning and memory.

 In 2013 Kamil was honoured by the Comparative Cognition Society for his contributions to the study of animal cognition.
</item 19>

<item 20>
Richard W. Aldrich
Richard Warren Aldrich is an American neuroscientist who is currently the Karl Folkers Chair of Interdisciplinary Medical Research and Professor of Neurobiology
in the School of Biological Sciences at the University of Texas.

 Graduating from the University of Arizona with a BS in Biological Sciences (1975), Aldrich went on to earn a Ph. D. in Neuroscience from Stanford University
(1980).

 After completing a post-doctoral fellowship in physiology at Yale University under the direction of W. Knox Chandler and Charles F. Stevens, Aldrich was hired
to teach at Yale, instructing in the Department of Molecular Neurobiology.

 In 1985, Aldrich returned to Stanford to teach neurobiology and physiology, eventually serving as Chair of the Department of Molecular and Cellular Physiology
from 2001 to 2004.

 He was an Investigator in the Howard Hughes Medical Institute from 1990 until 2006.

 Aldrich's research has focused on the "molecular mechanisms of ion channel function and their role in electrical signaling."

 Aldrich has served as the President of the Society of General Physiologists and the Biophysical Society.
</item 20>
=== END ITEM id=8afdae27454e86df ===

=== ITEM id=e6e6a8b17c8d491f ===
Gold sentences and facts:
Sentence 0:  His siblings were Abby, Nelson, Laurance, Winthrop, and David.
  Fact 0.0: Abby was his sibling.
  Fact 0.1: Nelson was his sibling.
  Fact 0.2: Laurance was his sibling.
  Fact 0.3: Winthrop was his sibling.
  Fact 0.4: David was his sibling.
Sentence 1: David Rockefeller (June 12, 1915 – March 20, 2017) was an American banker who was chairman and chief executive of Chase Manhattan Corporation.
  Fact 1.0: David Rockefeller lived from June 12, 1915 to March 20, 2017.
  Fact 1.1: David Rockefeller was an American banker.
  Fact 1.2: David Rockefeller was chairman of Chase Manhattan Corporation.
  Fact 1.3: David Rockefeller was chief executive of Chase Manhattan Corporation.

Retrieved items:
<item 1>
David Rockefeller
David Rockefeller (June 12, 1915 – March 20, 2017) was an American banker who was chairman and chief executive of Chase Manhattan Corporation.

 He was the oldest living member of the Rockefeller family and family patriarch from August 2004 until his death in March 2017.

 Rockefeller was a son of John D. Rockefeller Jr. and Abby Aldrich Rockefeller, and a grandson of John D. Rockefeller and Laura Spelman Rockefeller.
</item 1>

<item 2>
383 Madison Avenue
383 Madison Avenue is an office building owned and occupied by JP Morgan Chase in New York City on a full block bound by Madison Avenue and Vanderbilt Avenue
between East 46th and 47th Streets.

 Formerly known as the Bear Stearns Building, it housed the world headquarters of the now-defunct Bear Stearns from the building's completion until Bear's
collapse and sale to JPMorgan Chase in 2008.

 The building now houses the New York offices for J.P. Morgan's investment banking division, which formerly occupied 277 Park Avenue.

 Both 383 Madison and 277 Park are adjacent to JPMorgan Chase's world headquarters at 270 Park Avenue.
</item 2>

<item 3>
Charles A. Agemian
Charles A. Agemian (July 22, 1909 – March 30, 1996) was an American banker who took early retirement from Chase Manhattan Bank, where he was executive vice
president of operations, to become chairman and chief executive officer of the Hackensack Trust Co., which later was renamed Garden State National Bank.
</item 3>

<item 4>
Rockefeller Brothers Fund
The Rockefeller Brothers Fund (RBF) is a philanthropic foundation created and run by members of the Rockefeller family.

 It was founded in New York City in 1940 as the primary philanthropic vehicle for the five third-generation Rockefeller brothers: John D. Rockefeller III,
Nelson, Laurance, Winthrop and David.

 It is distinct from the Rockefeller Foundation.

 The Rockefellers are an industrial, political, and banking family that made one of the world's largest fortunes in the oil business during the late 19th and
early 20th centuries.
</item 4>

<item 5>
John D. Rockefeller III
John Davison Rockefeller III (March 21, 1906 – July 10, 1978) was a philanthropist and third-generation member of the prominent Rockefeller family.

 He was the eldest son of philanthropists John D. Rockefeller Jr. and Abby Aldrich Rockefeller.

 His siblings were Abby, Nelson, Laurance, Winthrop, and David.
</item 5>

<item 6>
JPMorgan Chase
JPMorgan Chase & Co. is a U.S. multinational banking and financial services holding company headquartered in New York City.

 It is the largest bank in the United States, the world's sixth largest bank by total assets, with total assets of US$2.5 trillion, and the world's second most
valuable bank by market capitalization, after ICBC.

 It is a major provider of financial services, and according to "Forbes" magazine is the world's sixth largest public company based upon a composite ranking.

 The hedge fund unit of JPMorgan Chase is the second largest hedge fund in the United States.

 The company was formed in 2000, when Chase Manhattan Corporation merged with J.P. Morgan & Co.
</item 6>

<item 7>
John Hay Whitney
John Hay Whitney (August 17, 1904 – February 8, 1982), colloquially known as Jock Whitney, was U.S. Ambassador to the United Kingdom, publisher of the "New York
Herald Tribune", and president of the Museum of Modern Art.

 He was a member of the Whitney family.
</item 7>

<item 8>
Chase Bank
JPMorgan Chase Bank, N.A., doing business as Chase Bank, is a national bank that constitutes the consumer and commercial banking subsidiary of the U.S.
multinational banking and financial services holding company, JPMorgan Chase.

 The bank was known as Chase Manhattan Bank until it merged with J.P. Morgan & Co. in 2000.

 Chase Manhattan Bank was formed by the merger of the Chase National Bank and The Manhattan Company in 1955.

 The bank has been headquartered in Columbus, Ohio since its merger with Bank One Corporation in 2004.

 The bank acquired the deposits and most assets of Washington Mutual.
</item 8>

<item 9>
Hope Aldrich Rockefeller
Hope Aldrich Rockefeller (born May 17, 1938) is an American newspaper publisher.

 She is the eldest daughter of philanthropist John Davison Rockefeller III (1906–1978) and Blanchette Ferry Hooker (1909–1992).

 Her elder brother is former Senator John Davison "Jay" Rockefeller IV (born 1937).
</item 9>

<item 10>
William B. Harrison Jr.
William B. Harrison Jr., born August 12, 1943, in Rocky Mount, North Carolina, is the former CEO and chairman of JPMorgan Chase.

 He attended high school at Virginia Episcopal School, where he was a basketball star.

 He attended the University of North Carolina at Chapel Hill, where he was admitted to the Zeta Psi fraternity.

 Having risen through the ranks of Chemical Bank before succeeding Walter V. Shipley during the Chemical Bank takeover of the Chase Manhattan Corporation, he
and Douglas A. Warner III, then CEO of J.P. Morgan & Co., were the principal architects of the US$30.9 billion Chase and J.P. Morgan & Co. merger of 2000.

 Harrison has been a director of the Firm or a predecessor institution since 1991.

 Harrison is also a director of Merck & Co., Inc.
</item 10>

<item 11>
Roscoe Channing
Roscoe H. Channing, Jr. (January 7, 1868 – April 1, 1961) was an All-American football player, member of the Rough Riders and mining executive.

 Channing was an All-American halfback for Princeton University.

 He was one of eleven players selected by Caspar Whitney for the first ever College Football All-America Team in 1889.

 When the Spanish–American War commenced in 1898, Channing enlisted in Theodore Roosevelt's Rough Riders.

 Roosevelt took pride in how many Ivy League football players enlisted in the Rough Riders.

 Channing later went into the mining business and managed the mining operations of the Whitney family.

 In the 1920s, he formed a partnership with his friend Cornelius Vanderbilt Whitney.

 The two formed the Hudson Bay Mining and Smelting Company in Flin Flon, Saskatchewan, Canada, and Channing served as the company's President.

 Channing died in 1961.
</item 11>

<item 12>
Wheelock Whitney
Wheelock Whitney may refer to one of three members of the Whitney family:
</item 12>

<item 13>
270 Park Avenue
270 Park Avenue (also known as the JPMorgan Chase Tower and formerly the Union Carbide Building) is a high-rise office building located in Midtown Manhattan,
New York City.

 It was designed by Natalie de Blois for Skidmore, Owings & Merrill.
</item 13>

<item 14>
James Scollay Whitney
James Scollay Whitney (May 19, 1811 – October 24, 1878) was an American business executive and politician.

 He was the father of Henry Melville Whitney and William Collins Whitney, founders of the Whitney family business interests.
</item 14>

<item 15>
Rockefeller family
The Rockefeller family ( ) is an American industrial, political, and banking family that made one of the world's largest fortunes in the oil business during the
late 19th and early 20th centuries, with John D. Rockefeller and his brother William Rockefeller primarily through Standard Oil.

 The family is also known for its long association with and control of Chase Manhattan Bank.

 They are considered to be one of the most powerful families, if not the most powerful family, in the history of the United States.
</item 15>

<item 16>
Charles Andrew Whitney
Charles Andrew Whitney (November 14, 1864- December 31, 1912) was an American businessman and industrialist in the late 19th century, born in Princeton,
Massachusetts.

 He was part of the prominent American Whitney family.

 In 1859, Charles, his brother Levi L. Whitney, and Orville E. Thompson helped lead the large-scale manufacturing of leather boots and shoes in Chicago and were
attributed with successfully running the first factory of its kind there.

 Whitney himself held patents for the manufacture of leather.
</item 16>

<item 17>
Robin Chase
Robin Chase is a transportation entrepreneur.

 She is co-founder and former CEO of Zipcar.

 She is also the founder and former CEO of Buzzcar, a peer-to-peer car sharing service, acquired by Drivy.

 She also started the defunct GoLoco.org, a ride-sharing company.

 She is co-founder and Executive Chairman of Veniam, a vehicle network communications company.

 She authored the book, Peers Inc: How People and Platforms are Inventing the Collaborative Economy and Reinventing Capitalism.
</item 17>

<item 18>
Allen Klein
Allen Klein (December 18, 1931 July 4, 2009) was an American businessman, music publisher, writers' representative, filmmaker and record label executive, most
noted for his tough persona and aggressive, innovative negotiation tactics, many of which established higher industry standards for compensating recording
artists.

 He founded ABKCO Music & Records Incorporated.

 Klein revolutionized the income potential of recording artists, who previously had been routinely victimized by onerous record company contracts.

 He first scored massive monetary and contractual windfalls for Buddy Knox and Jimmy Bowen, one-hit rockabillies of the late 1950s, then parlayed his early
successes into a position managing Sam Cooke, and eventually managed the Beatles and the Rolling Stones simultaneously, along with many other artists, becoming
one of the most powerful individuals in the music industry during his era.
</item 18>

<item 19>
Walter V. Shipley
Walter V. Shipley (born November 2, 1935) was the former Chairman and Chief Executive Officer of Chase Manhattan Bank and, before that, the company with which
it merged Chemical Bank.

 Shipley was named chief executive of Chemical in 1981 and held the position through 1999 and remained at the bank as chairman through January 2000, just prior
to the bank's merger with J.P. Morgan & Co..

 During his 18-year tenure, Shipley oversaw Chemical's mergers with Texas Commerce Bank in 1987, Manufacturers Hanover in 1991 and Chase Manhattan Bank in 1996.
</item 19>

<item 20>
Alida Rockefeller Messinger
Alida Ferry Rockefeller (born 1948) is an American philanthropist.

 She is the youngest daughter of John Davison Rockefeller III (1906–1978) and Blanchette Ferry Hooker (1909–1992), and a fourth-generation member of the
Rockefeller family.

 Her brother is former Senator John Davison "Jay" Rockefeller IV (born 1937).

 According to an account in "The New York Times", Alida was only five years old when her father began to teach her about philanthropy.

 She said:
</item 20>
=== END ITEM id=e6e6a8b17c8d491f ===

=== ITEM id=218738a2b715a8af ===
Gold sentences and facts:
Sentence 0: Bluebeard's Castle (Hungarian: A kékszakállú herceg vára ; literally: "The Blue-Bearded Duke's Castle") is a one-act opera by Hungarian composer Béla Bartók.
  Fact 0.0: Bluebeard's Castle is a one-act opera.
  Fact 0.1: Bluebeard's Castle is by Hungarian composer Béla Bartók.
  Fact 0.2: The Hungarian title of Bluebeard's Castle is A kékszakállú herceg vára.
  Fact 0.3: Literally, the Hungarian title means The Blue-Bearded Duke's Castle.
Sentence 1: Agrippina (HWV 6) is an "opera seria" in three acts by George Frideric Handel with a libretto by Cardinal Vincenzo Grimani.
  Fact 1.0: Agrippina (HWV 6) is an opera seria.
  Fact 1.1: Agrippina (HWV 6) has three acts.
  Fact 1.2: Agrippina (HWV 6) is by George Frideric Handel.
  Fact 1.3: Agrippina (HWV 6) has a libretto by Cardinal Vincenzo Grimani.

Retrieved items:
<item 1>
Romolo ed Ersilia (Hasse)
Romolo ed Ersilia is an opera in three acts composed by Johann Adolph Hasse to an Italian-language libretto by Pietro Metastasio.

 The opera was commissioned by Empress Maria Theresa to celebrate the marriage of her son Leopold to Maria Luisa of Spain.

 The opera was first performed on 6 August 1765, the day after their wedding, in the court theatre of the Imperial Palace in Innsbruck.

 The opera received its first performance in modern times in 2011 during the Innsbruck Festival of Early Music.
</item 1>

<item 2>
L'Arlésienne (Bizet)
Georges Bizet composed L'Arlésienne as incidental music to Alphonse Daudet's play of the same name, usually translated as "The Girl from Arles".

 It was first performed on 1 October 1872 at the Vaudeville Theatre (now a cinema known as the Gaumont Opéra).

 Bizet's music consists of 27 numbers (some only a few bars) for voice, chorus, and small orchestra, ranging from short solos to longer entr'actes. Bizet
himself played the harmonium backstage at the premiere performance.
</item 2>

<item 3>
The Heiress (1786 play)
The Heiress is a comedy play by the British playwright and soldier John Burgoyne.

 The play debuted at the Drury Lane Theatre on 14 January 1786.

 It concerns the engagement of Lord Gayville to Miss Alscrip, a fashionable woman he believes to be an heiress.

 Gayville later discovers that the woman who really stands to inherit the fortune is his true love Miss Clifford.

 The play was an enormous success, running for 31 performances in its initial season and being revived again the following year.

 The play was initially anonymous, but Burgoyne was soon widely reported to be the author and he acknowledged this after the play's debut.
</item 3>

<item 4>
Bernhard Bötel’s roles ranged from Mozart’s Belmonte to Verdi’s Duke of Mantua. The entries survey operas across eras: Gluck’s reform works *Orfeo ed Euridice*
(1762) and *Paride ed Elena* (1770); Hasse’s *Romolo ed Ersilia* (1765); Rossini’s *Mosè in Egitto* (1818); and later works by Donizetti, Bernstein,
</item 4>

<item 5>
Commedia dell’arte, Italy’s 16th–18th-century professional masked theatre, combined scripted scenarios, improvisation, pantomime and comic lazzi. Stock figures
included Harlequin, Columbina, Pierrot, Pedrolino, Tartaglia and French clown-servant Gilles. Niccolò Barbieri (1586–1641), actor-writer known as Beltrame,
created Scapino; his play *L’inavertito* inspired M
</item 5>

<item 6>
The Spectre Knight
The Spectre Knight is a one-act "fanciful operetta" with a libretto by James Albery and music by Alfred Cellier.

 It was first performed on 9 February 1878 at the Opera Comique by the Comedy Opera Company as a companion piece to "The Sorcerer".

 The piece continued to run until 23 March 1878 and was revived by the company from 28 May 1878 to 10 August 1878 as a companion piece to "H.M.S. Pinafore".

 The piece had a run in New York in 1880 and was toured in Britain and America.
</item 6>

<item 7>
Lucrezia Borgia (play)
Lucrezia Borgia (French: "Lucrèce Borgia" ) is an 1833 play by the French writer Victor Hugo.

 It is a historical work portraying the Renaissance-era Italian aristocrat Lucrezia Borgia.

 The play (along with "Angelo, Tyrant of Padua") is believed to have been a major influence on Oscar Wilde's "The Duchess of Padua" (1891).
</item 7>

<item 8>
Senza sangue
Senza sangue (Without blood) an opera in one act by Péter Eötvös with a libretto by Mari Mezei.

 It is based on the second part of the novel of the same name by Alessandro Baricco and is intended to be performed jointly with Béla Bartók's one-act
"Bluebeard's Castle".

 The concert première was given by the Cologne Philharmonic Orchestra on 1 May 2015.

 It was premièred in full on 15 May 2016 at the Festival d'Avignon.

 It is his tenth opera.

 Anne Sofie von Otter, who gave the New York première with the New York Philharmonic, said: "“The piece is not at all easy for the two singers... [It’s] hard to
find the pitch; you have to work it into the voice, unless of course you happen to have perfect pitch, which I don’t."
</item 8>

<item 9>
Das geheime Königreich
Das geheime Königreich ("The Secret Kingdom") is an opera in one act with words and music by Ernst Krenek, his Op.

 50 and the second of three one-acters (with "Der Diktator" and "Schwergewicht, oder Die Ehre der Nation") which premiered on 6 May 1928 at the Hessisches
Staatstheater Wiesbaden as part of the Mai-Festwoche Wiesbaden.

 It is subtitled "Märchenoper in 1 Akt " (fairy-tale opera in one act) and has been called a satirical fairy-tale opera.
</item 9>

<item 10>
Vaněk plays
The Vaněk plays are a set of plays to which the character Ferdinand Vaněk is central.

 Vaněk first appeared in the play "Audience" by Václav Havel.

 He subsequently appeared in three other plays by Havel ("Protest", "Unveiling", and "Dozens of Cousins"), as well as plays by his friends and colleagues,
including Pavel Landovský and Tom Stoppard.
</item 10>

<item 11>
Orfeo ed Euridice
Orfeo ed Euridice (French version: Orphée et Eurydice ; English: "Orpheus and Eurydice") is an opera composed by Christoph Willibald Gluck based on the myth of
Orpheus, set to a libretto by Ranieri de' Calzabigi.

 It belongs to the genre of the "azione teatrale", meaning an opera on a mythological subject with choruses and dancing.

 The piece was first performed at the Burgtheater in Vienna on 5 October 1762 in the presence of Empress Maria Theresa.

 "Orfeo ed Euridice" is the first of Gluck's "reform" operas, in which he attempted to replace the abstruse plots and overly complex music of "opera seria" with
a "noble simplicity" in both the music and the drama.
</item 11>

<item 12>
Bluebeard's Castle
Bluebeard's Castle (Hungarian: A kékszakállú herceg vára ; literally: "The Blue-Bearded Duke's Castle") is a one-act opera by Hungarian composer Béla Bartók.

 The libretto was written by Béla Balázs, a poet and friend of the composer, and is written in Hungarian, based on the French literary tale "La Barbe bleue" by
Charles Perrault.

 The opera lasts only a little over an hour and there are only two singing characters onstage: Bluebeard ("Kékszakállú "), and his new wife Judith ("Judit " );
the two have just eloped and Judith is coming home to Bluebeard's castle for the first time.
</item 12>

<item 13>
Agrippina (opera)
Agrippina (HWV 6) is an "opera seria" in three acts by George Frideric Handel with a libretto by Cardinal Vincenzo Grimani.

 Composed for the 1709–10 Venice "Carnevale" season, the opera tells the story of Agrippina, the mother of Nero, as she plots the downfall of the Roman Emperor
Claudius and the installation of her son as emperor.

 Grimani's libretto, considered one of the best that Handel set, is an "anti-heroic satirical comedy", full of topical political allusions.

 Some analysts believe that it reflects Grimani's political and diplomatic rivalry with Pope Clement XI.
</item 13>

<item 14>
Armand Castelmary
Armand Castelmary, real name Comte Armand de Castan, born Toulouse 16 August 1834, died New York City 10 February 1897, was a French operatic bass.

 He created roles in three major premieres at the Paris Opera – Don Diego in "L'Africaine" by Meyerbeer (1865), the Monk in Verdi's "Don Carlos" (1867), and
Horatio in Ambroise Thomas's "Hamlet" (1868).

 Castelmary also appeared at opera houses in England and the United States, and died onstage at the Metropolitan Opera House, New York, during a performance of
"Martha" by Friedrich von Flotow.
</item 14>

<item 15>
Bernhard Bötel
His stage repertoire included Belmonte in Wolfgang Amadeus Mozart's "Die Entführung aus dem Serail", Chapelou in Adolphe Adam's "Le postillon de Lonjumeau",
Count Almaviva in Gioachino Rossini's "The Barber of Seville", Daniel in Franz Lehár's "The Merry Widow", the Duke of Mantua in Giuseppe Verdi's "Rigoletto",
Gabriel von Eisenstein in Johann Strauss II's "Die Fledermaus", Indigo in Strauss' "Indigo und die vierzig Räuber", Jeník in Bedřich Smetana's "The Bartered
Bride", Paolino in Domenico Cimarosa's "Il matrimonio segreto", Pâris in Jacques Offenbach's "La belle Hélène", Pietro in Franz von Suppé's "Boccaccio", and
Wilhelm Meister in Ambroise Thomas' "Mignon".
</item 15>

<item 16>
Arlecchino (opera)
Arlecchino, "oder Die Fenster" ("Harlequin, or The Windows", is a one-act opera with spoken dialog by Ferruccio Busoni, with a libretto in German, composed in
1913.

 He completed the music for the opera while living in Zurich in 1916.

 It is a number opera written in neo-classical style and includes ironic allusions to operatic conventions and situations typical of the late 18th and early
19th centuries.

 It even includes a parody of a duel.
</item 16>

<item 17>
The Carp (opera)
The Carp is a one-act comic opera (styled "a whimsicality") with a libretto by Frank Desprez and music by Alfred Cellier.

 It was first produced at the Savoy Theatre from 13 February 1886 to 19 January 1887, as a companion piece to "The Mikado".

 It was then revived as companion to "Ruddigore" from 21 February 1887 to 5 November 1887.

 The piece also toured throughout 1888.
</item 17>

<item 18>
The Padlock
The Padlock is a two-act 'afterpiece' opera by Charles Dibdin.

 The text was by Isaac Bickerstaffe.

 It debuted in 1768 at the Drury Lane Theatre in London as a companion piece to "The Earl of Warwick".

 It partnered other plays before a run of six performances in tandem with "The Fatal Discovery" by John Home.

 "The Padlock" was a success, largely due to Dibdin's portrayal of Mungo, a blackface caricature of a black servant from the West Indies.

 The company took the production to the United States the next year, where a portrayal by Lewis Hallam, Jr. as Mungo met with even greater accolades.

 The libretto was first published in London in 1768 (?)

 and in Dublin in 1775.

 The play remained in regular circulation in the U.S. as late as 1843.

 It was revived by the Old Vic Company in London and on tour in the UK in 1979 in a new orchestration by Don Fraser and played in a double-bill with Garrick's
"Miss In Her Teens".
</item 18>

<item 19>
Daphne (opera)
Daphne, Op.

82, is an opera in one act by Richard Strauss, subtitled "Bucolic Tragedy in One Act".

 The German libretto was by Joseph Gregor.

 The opera is based loosely on the mythological figure Daphne from Ovid's "Metamorphoses" and includes elements taken from "The Bacchae" by Euripides.

 The opera premiered at the Semperoper in Dresden on 15 October 1938, originally intended as a double bill with Strauss' "Friedenstag", but as the scale of
"Daphne" grew, that idea was abandoned.

 The conductor of the first performance was Karl Böhm, to whom the opera was dedicated.
</item 19>

<item 20>
The Colleen Bawn
The Colleen Bawn, or The Brides of Garryowen is a melodramatic play written by Irish playwright Dion Boucicault.

 It was first performed at Miss Laura Keene's Theatre, New York, on 27 March 1860 with Laura Keene playing Anne Chute and Boucicault playing Myles na Coppaleen.

 It was most recently performed in Dublin at the Project Arts Centre in July and August 2010.

 Several film versions have also been made.
</item 20>
=== END ITEM id=218738a2b715a8af ===
