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

=== ITEM id=f5b18b3cfe4b7042 ===
Gold sentences and facts:
Sentence 0: No . overall No. in season Italian Title / RAI English Title 4Kids English title Italian air date American air date `` Una Fata a Gardenia '' / `` An Unexpected Event '' `` It Feels Like Magic '' 28 January 2004 ( 2004 - 01 - 28 ) 19 June 2004 While on summer vacation , Bloom , an ordinary 16 - year - old high school girl living on Earth , encounters a battle between a 17 - year - old fairy named Stella and an ogre named Knut . As Stella 's magic scepter is stolen , Bloom intervenes , discovering that she has magical powers and manages to turn the tide . Stella invites Bloom to attend Alfea , a school for fairies , to fully master her new powers . Knut returns with more ghouls and a troll , launching a surprise attack at Bloom 's home . Stella and Bloom call in the Specialists , a group of boys from Magix at Red Fountain , a school for boys , who capture the troll and defeat Knut . Sky , Brandon , Timmy , and Riven . The next morning , Bloom has agreed to go to Alfea . `` Benvenuti a Magix ! '' / `` Welcome to Magix ! '' `` More Than High School '' 30 January 2004 ( 2004 - 01 - 30 ) 26 June 2004 Bloom arrives at Alfea , under the name Princess Varanda of Callisto , a student who had declined her admission . She is introduced to her apartment mates , Musa , Tecna , and Flora . The girls then go for a day out in Magix City . While calling her parents , she spots Knut spying on her friends , and follows him . She learns that Knut is working for the Trix : three witches from the school of Cloud Tower named Icy , Darcy , and Stormy . After pitifully trying to defend herself , Bloom is captured by the Trix , but the other girls rescue her . Bloom reveals her real name . When the girls are caught sneaking back into school , Bloom confesses her real name to Headmistress Faragonda and discipline head Griselda , but Faragonda forgives her transgression and lets her attend the school . The girls agree on Bloom 's name for their group : The Winx . `` L'anello di Stella '' / `` Alfea College for Fairies '' `` Save the First Dance '' 2 February 2004 ( 2004 - 02 - 02 ) 3 July 2004 Alfea and the neighboring boys school , Red Fountain , prepare for a ball to begin the school year . However , Headmistress Griffon of Cloudtower plans to spoil the ball as revenge for being excluded . She picks The Trix 's suggestion of replacing the magic egg gifts with snake - rat eggs . While Bloom prepares her dress for the ball , she spots the Trix casting a spell on the eggs , so she tells her friends , and they reverse the spell in time for the ball . Later Bloom spots the Trix trying to steal Stella 's ring , and tries to fight them off , transforming in a fairy for the first time . Although the Trix are able to escape , the other Winx girls inform Bloom that Stella 's ring is safe and that they swapped the contents of the case with a baby duck ( Pepe ) that bonds with Icy . `` La palude di Melmamora '' / `` The Black - Mud Swamp '' `` The Voice of Nature '' 4 February 2004 ( 2004 - 02 - 04 ) 10 July 2004 As part of Professor Palladium 's field trip , the class must navigate the Black - Mud Swamp to reach a clearing in the Gloomy - Wood Forest by listening to nature and without using any magic . The boys from Red Fountain are transporting a troll prisoner but the Trix cause their aircraft to crash land , and the troll is freed . The Winx and the Red Fountain boys end up meeting in the swamp , and must work together , despite their differences , to find their way out . They encounter the troll who is harassing some other Alfea fairies , and chase him off , however , the Trix find the troll and send him away . Although the Red Fountain boys failed to deliver the troll , they remark they are starting to feel like a team . The Winx girls , although they finished last in their assignment , are commended by their teachers for their helping others . 5 5 `` Appuntamento al buio '' / `` Date with Disaster '' `` Date with Disaster '' 6 February 2004 ( 2004 - 02 - 06 ) 17 July 2004 While the Winx are on kitchen duty , Stella is invited on a date with Prince Sky ( Brandon ) at the brand - new Black Lagoon restaurant and also asks for help on picking out an outfit . While selecting her attire , Stella decides not to wear the ring of Solaria and gives it to Bloom for safekeeping ( believing she wo n't need her magic powers ) . The next morning , Stella starts acting completely different , becoming irritable and refusing to say antything about last night . During classes , Bloom notices that Stella is absent and goes back to their dorm to check , only to find Stella has torn the room apart ! An enraged Stella begins asks Bloom where her ring is , and eventually blasts her when she does n't say . Stella then suddenly vanishes , leaving the other four to find Prince Sky at Redfountain for information . To their shock , Sky says he worked out all night and he never wrote the invitation . The Winx then decide to find the Black Lagoon , only it does n't show up on Tecna 's map , and no one in the city seems to know where it is . Just as Musa is ready to quit , a strange man gives them the exact location . The girls find a beautiful restaurant on the edge of town , though Flora finds it strange how the gorgeous tree feels dead . She quickly reveals that an illusion has been cast ; revealing a run - down shack . The Winx venture inside and find Stella who begins attacking them ! The girls transform , and quickly learn that the entire date was a plot by the Trix . They sent the fake invitation and kidnapped her to get her ring of Solaria ! However , when she did n't wear it , they sent Darcy disguised as Stella back to Alfea to find it . The Trix also reveal the real Stella trapped in magic energy rings and force Bloom into an ultimatum ; hand over the ring or Icy will kill Stella . In the end , Bloom decides Stella is more important , transforms out of fairy form and gives them the ring , while also beginning her role as the unofficial leader . 6 6 `` Missione a Torrenuvola '' / `` Mission at Cloudtower '' `` Secret Guardian '' 9 February 2004 ( 2004 - 02 - 09 ) 24 July 2004 After returning to Alfea , Bloom researches the Ring of Solaria , hoping to find out what made the Trix go to such lengths to get it . Meanwhile , the Trix use a spell on the ring , hoping to access an extremely powerful magic known as the Dragon Flame , only to have their spell blow up in their faces as the ring proves negative ! An infuriated Icy throws the ring away and plans to begin the search all over again . Back at Alfea , Bloom learns more on the ring of Solaria , but also learns about the Dragon Flame . Bloom then turns to Faragonda for answers , who tells her that the Dragon Flame was the energy of the Great Dragon , who created the magical universe and later rested on the planet Domino . That night , the Winx plan to infiltrate Cloud Tower to retrieve Stella 's ring ( since she ca n't transform without it ) . Using the same secret tunnel the Trix used earlier , the girls sneak into Cloudtower without a hitch while the Trix are out . After searching their room , Stella finds her ring , but the tunnel does n't reopen and the Winx are forced to find the main exit without getting caught . While exploring , the Winx stumble upon Cloudtower 's archive which contains history on every person in the Magic dimension . A curious Bloom spots a book with her name on it and tries to read more on her past , but quickly regrets it when it turns into a trap that alerts Headmistress Griffin ! The Winx try to make a hasty escape , but Griffin sends Bako monsters to scare them out ! After using their magic to fight the monsters , the Winx are led to a dead end . In a panic to destroy the last monster , Stella accidentally sets the room on fire ! As the Winx begin to suffocate , a mysterious voice guides Bloom to an exit , allowing them to leave Cloudtower . Though the ring was recovered , the Winx are busted since Griffin already called Faragonda hours ago . As punishment , Faragonda temporarily extracts all their powers . 7 7 `` A che servono gli amici ? '' / `` Friends in Need '' `` Grounded '' 11 February 2004 ( 2004 - 02 - 11 ) 31 July 2004 The Winx have lost all their magic as punishment for sneaking into Cloudtower , but to make matters worse , Griselda tasks them with cleaning the entire school without their magic ( or technology , much to Tecna 's dismay ) while the rest of the students and faculty go to a concert . Problems continue as Tecna struggles with no gadgets to help her , causing her to wear a bucket on her head and attempt to use a broom , while Musa , Stella and Bloom have a water fight , wasting their time , energy and supplies . In order to make the punishment lighter , the girls secretly invite the boys from Redfountain over after everyone has left , claiming to be throwing an all - night party . Meanwhile , the Trix use the opportunity to sneak into a near - empty Alfea to find the real source of the Dragon Flame . The boys arrive and instead learn they 'll be working as janitors , though they still play music as they work . Soon after , the Trix teleport to Alfea and summon the vacuums to guide them towards the Dragon Flame , while distracting the gang by summoning a monster . The Winx and specialists quickly meet their distraction , and while the boys try to fight with their weapons , their quickly knocked aside . The Winx , despite having no magic , manage to outsmart the beast by using floor cleaner . Unable to find the Dragon Flame , the Trix depart to Cloudtower , unseen by anyone while the Specialists head back to Redfountain . The next morning , Faragonda sees the damage and hears the story from the Winx and as a reward for defeating an adversary using only wits and resourcefulness , the Winx 's powers are returned to them . 8 8 `` La festa della rosa '' / `` A Friendship Sundered '' `` The Day of the Rose '' 13 February 2004 ( 2004 - 02 - 13 ) 7 August 2004 During the Rose Festival , both Bloom and Riven unwittingly fall into a trap by the Trix to divide the close relationship between the Specialists and the Winx . In the end , Riven thinks that Darcy has saved him in a racing crash and he blames Bloom for what happened then gets mad at his friends for believing Bloom over him and transfers out of the squad of Specialists along with Darcy . 9 9 `` Il tradimento di Riven '' / `` Betrayed ! '' `` Spelled '' 16 February 2004 ( 2004 - 02 - 16 ) 14 August 2004 There are hostilities between the Winx due to Stella 's behavior , and Musa 's feelings for Riven are strained . In a fight with the Trix , the possessor of the Dragon 's Flame is revealed to be Bloom . 10 10 `` La fiamma del drago '' / `` Bloom Tested '' `` Magical Reality Check '' 18 February 2004 ( 2004 - 02 - 18 ) 21 August 2004 It 's time for Bloom 's magical midterm test in a virtual reality machine . The Trix mess with the computer so they can enter it and test her to be sure of Bloom is indeed the one who possesses the Dragon Flame . 11 11 `` Il regno delle ninfe '' / `` The Monster and The Willow '' `` Junior League '' 20 February 2004 ( 2004 - 02 - 20 ) 28 August 2004 Flora experiments with her plants to study for her test . Stella ( who had her clothes torn apart by a plant ) and Tecna ( who was attacked by a plant ) tell Flora to move the plants . She moves them to Black - Mud Swamp . Flora seeks help from the Water Nymphs in finding a special plant . The Water Nymphs tell the Winx about a monster which has been terrorizing them and the Winx decide to fight it . 12 12 `` Miss Magix '' 23 February 2004 ( 2004 - 02 - 23 ) 4 September 2004 On the day before a big test , Stella enters a beauty contest . Lucy from Cloud Tower does too , with help from the Trix , who want to play a bad prank on Lucy by first making her pretty , sabotaging the performances of the other contestants , and then breaking the spell in front of everyone once she has earned the Miss Magix prize . In the end , Stella wins and kept her promise to Bloom , which was to study all night for the test the next morning . Although Stella makes a few mistakes but because she studied after the pageant , she passes . 13 13 `` La figlia del fuoco '' / `` A Great Secret Revealed '' `` Meant to Be '' 25 February 2004 ( 2004 - 02 - 25 ) 11 September 2004 Bloom returns to Earth during spring break . She discovers she can read people 's auras , and she casts her doubts on a pending business deal regarding her mother 's flower shop . A vision was unlocked while putting out a fire in her mother 's flower shop . She also discovers that Mike found her as a baby while tackling a fire , meaning Bloom 's not Mike and Vanessa 's biological daughter . 14 14 `` Il segreto di Bloom '' / `` Bloom 's Dark Secret '' `` Witch Trap '' 27 February 2004 ( 2004 - 02 - 27 ) 18 September 2004 Bloom 's curiosity about her past and magical powers begin to interfere with her confidence and she arranges to go to Cloud Tower with Brandon to seek answers . Bloom meets a kind witch named Mirta . 15 15 `` Voci dal passato '' / `` Honor Above All '' `` Pushing the Envelope '' 1 March 2004 ( 2004 - 03 - 01 ) 25 September 2004 A pending test by Professor Wizgiz worries the Winx Club . Bloom accidentally finds the answers to the test . 16 16 `` Il nemico nell'ombra '' / `` Cold Spell '' `` The Nightmare Monster '' 3 March 2004 ( 2004 - 03 - 03 ) 2 October 2004 In another attempt to harness the power of the Dragon 's Flame , the Trix send a nightmare monster to terrorise the dreams of the Winx . 17 17 `` Il segreto di Brandon '' / `` Secrets Within Secrets '' `` Royal Heartbreak '' 5 March 2004 ( 2004 - 03 - 05 ) 9 October 2004 During festivities at Redfountain , Bloom encounters Princess Diaspro , who claims she is betrothed to Brandon , whom she keeps calling Sky . Bloom finds out that Sky and Brandon switched identities , because `` Sky '' wanted to live a normal life for once . 18 18 `` Addio Magix ! '' / `` The Font of Dragon Fire '' `` Senior Witches Go to Earth '' 8 March 2004 ( 2004 - 03 - 08 ) 16 October 2004 Upset about the events at Redfountain , Bloom returns to Earth . The Trix take advantage of the situation and attack her on Earth . The witches reveal to Bloom that she is the surviving heir to planet Domino ( Sparks ) , and they steal the Dragon Fire from her . 19 19 `` Attacco ad Alfea '' / `` The Fall of Magix '' `` The Army of Decay '' 10 March 2004 ( 2004 - 03 - 10 ) 23 October 2004 Bloom returns to Alfea following the events on Earth . The Trix take control of Cloud Tower and summon the Army of Decay to take control of Magix . 20 20 `` La scomparsa di Bloom '' / `` Mission to Domino '' `` Sparks of Hope '' 12 March 2004 ( 2004 - 03 - 12 ) 30 October 2004 To counter the powerful magic possessed by the Trix , the Winx Club go to planet Domino hoping to find the Dragon 's Flame . Redfountain is attacked by the Army of Decay . 21 21 `` Trappola di ghiaccio '' / `` The Crown of Dreams '' `` The Frozen Palace '' 15 March 2004 ( 2004 - 03 - 15 ) 6 November 2004 In the ruins of Domino ( Sparks ) , the Winx are attacked during their exploration . In Magix , Redfountain is destroyed by the Trix . 22 22 `` Il ritorno di Riven '' / `` Storming Cloudtower '' `` Mission to Cloud Tower '' 17 March 2004 ( 2004 - 03 - 17 ) 13 November 2004 The Army of Decay forces the retreat of the population to Alfea . The Winx go to Cloud Tower in attempt to retrieve the power of the Dragon 's Flame from the Trix . Riven rejoins the Specialists . 23 23 `` Fuga da Torrenuvola '' / `` Power Play '' `` The Search for the Flame '' 19 March 2004 ( 2004 - 03 - 19 ) 20 November 2004 The Trix torment the Winx for being unable to find the power of the Dragon 's Flame on Domino ( Sparks ) . The cadre and staff of Cloud Tower escape to Alfea . 24 24 `` Il mistero del lago '' / `` The Witches ' Siege '' `` Battle for Alfea '' 22 March 2004 ( 2004 - 03 - 22 ) 27 November 2004 The Army of Darkness launches an attack on Alfea . Bloom is guided to Lake Fortress of Light / Roccaluce by a mysterious voice . 25 25 `` Il sonno di Magix '' / `` The Ultimate Challenge '' `` The Great Witch Invasion '' 24 March 2004 ( 2004 - 03 - 24 ) 4 December 2004 The first attack on Alfea fails . Bloom follows the spirit of her older - sister Daphne and regains her Dragon Fire powers . The Trix lead the Army of Decay in a final attack on Alfea . 26 26 `` Battaglia finale '' / `` The Witches ' Downfall '' `` Fire and Ice '' 26 March 2004 ( 2004 - 03 - 26 ) 11 December 2004 As the Army of Darkness approaching Alfea and the Trix seeking to take complete control of the Magix Dimension , the Winx , except Bloom and including Alfea 's students and teachers take action to fend off the Trix from completely destroying algae to the ground before the Trix use the powers of the Dragon . RC1 RC1 `` Attack of the Senior Witches '' N / A 22 May 2004 A clip show episode made by 4Kids Entertainment featuring scenes from episodes 18 , 19 and 20 where the Trix attack Alfea , serving as a sneak preview to the first season .
  Fact 0.0: The table lists episodes with columns for the overall number, the season number, the Italian title / RAI English title, the 4Kids English title, the Italian air date and the American air date.
  Fact 0.1: Episode 5, 'Appuntamento al buio', has the RAI English title and the 4Kids English title 'Date with Disaster'.
  Fact 0.2: Episode 5 aired in Italy on 6 February 2004 and in America on 17 July 2004.
  Fact 0.3: While the Winx are on kitchen duty, Stella is invited on a date with Prince Sky (Brandon) at the brand-new Black Lagoon restaurant.
  Fact 0.4: Stella also asks for help picking out an outfit.
  Fact 0.5: While selecting her attire, Stella decides not to wear the ring of Solaria and gives it to Bloom for safekeeping, believing she won't need her magic powers.
  Fact 0.6: The next morning, Stella starts acting completely differently, becoming irritable and refusing to say anything about the previous night.
  Fact 0.7: During classes, Bloom notices that Stella is absent and goes back to their dorm to check.
  Fact 0.8: Bloom finds that Stella has torn the room apart.
  Fact 0.9: An enraged Stella asks Bloom where her ring is, and eventually blasts her when she does not say.
  Fact 0.10: Stella then suddenly vanishes, leaving the other four to find Prince Sky at Redfountain for information.
  Fact 0.11: Prince Sky says he worked out all night and never wrote the invitation.
  Fact 0.12: The Winx decide to find the Black Lagoon.
  Fact 0.13: The Black Lagoon does not show up on Tecna's map.
  Fact 0.14: No one in the city seems to know where the Black Lagoon is.
  Fact 0.15: Just as Musa is ready to quit, a strange man gives the girls the exact location of the Black Lagoon.
  Fact 0.16: The girls find a beautiful restaurant on the edge of town.
  Fact 0.17: Flora finds it strange how the gorgeous tree feels dead.
  Fact 0.18: An illusion has been cast, revealing a run-down shack.
  Fact 0.19: The Winx find Stella inside the shack, and she begins attacking them.
  Fact 0.20: The girls transform and learn that the entire date was a plot by the Trix.
  Fact 0.21: The Trix sent the fake invitation and kidnapped Stella to get her ring of Solaria.
  Fact 0.22: Because Stella did not wear the ring, the Trix sent Darcy disguised as Stella back to Alfea to find it.
  Fact 0.23: The Trix reveal the real Stella trapped in magic energy rings.
  Fact 0.24: The Trix force Bloom into an ultimatum: hand over the ring or Icy will kill Stella.
  Fact 0.25: Bloom decides Stella is more important, transforms out of fairy form and gives the Trix the ring.
  Fact 0.26: Bloom begins her role as the unofficial leader.
  Fact 0.27: Episode 6, 'Missione a Torrenuvola', has the RAI English title 'Mission at Cloudtower' and the 4Kids English title 'Secret Guardian'.
  Fact 0.28: Episode 6 aired in Italy on 9 February 2004 and in America on 24 July 2004.
  Fact 0.29: After returning to Alfea, Bloom researches the Ring of Solaria, hoping to find out what made the Trix go to such lengths to get it.
  Fact 0.30: The Trix use a spell on the ring, hoping to access an extremely powerful magic known as the Dragon Flame.
  Fact 0.31: The Trix's spell blows up in their faces as the ring proves negative.
  Fact 0.32: An infuriated Icy throws the ring away and plans to begin the search all over again.
  Fact 0.33: Bloom learns more about the Ring of Solaria at Alfea.
  Fact 0.34: Bloom learns about the Dragon Flame at Alfea.
  Fact 0.35: Bloom turns to Faragonda for answers.
  Fact 0.36: Faragonda tells Bloom that the Dragon Flame was the energy of the Great Dragon.
  Fact 0.37: The Great Dragon created the magical universe.
  Fact 0.38: The Great Dragon later rested on the planet Domino.
  Fact 0.39: That night, the Winx plan to infiltrate Cloud Tower to retrieve Stella's ring, since she cannot transform without it.
  Fact 0.40: The Winx use the same secret tunnel the Trix used earlier.
  Fact 0.41: The Winx sneak into Cloudtower without a hitch while the Trix are out.
  Fact 0.42: After searching their room, Stella finds her ring.
  Fact 0.43: The tunnel does not reopen, so the Winx must find the main exit without getting caught.
  Fact 0.44: The Winx stumble upon Cloudtower's archive, which contains history on every person in the Magic dimension.
  Fact 0.45: Bloom spots a book with her name on it and tries to read more about her past.
  Fact 0.46: The book turns into a trap that alerts Headmistress Griffin.
  Fact 0.47: Griffin sends Bako monsters to scare the Winx out.
  Fact 0.48: After using their magic to fight the monsters, the Winx are led to a dead end.
  Fact 0.49: In a panic to destroy the last monster, Stella accidentally sets the room on fire.
  Fact 0.50: As the Winx begin to suffocate, a mysterious voice guides Bloom to an exit, allowing the Winx to leave Cloudtower.
  Fact 0.51: The Winx's ring was recovered.
  Fact 0.52: The Winx are busted since Griffin already called Faragonda hours ago.
  Fact 0.53: As punishment, Faragonda temporarily extracts all the Winx's powers.
  Fact 0.54: Episode 7, 'A che servono gli amici?', has the RAI English title 'Friends in Need' and the 4Kids English title 'Grounded'.
  Fact 0.55: Episode 7 aired in Italy on 11 February 2004 and in America on 31 July 2004.
  Fact 0.56: The Winx have lost all their magic as punishment for sneaking into Cloudtower.
  Fact 0.57: Griselda tasks the Winx with cleaning the entire school without their magic or technology.
  Fact 0.58: The rest of the students and faculty go to a concert while the Winx clean.
  Fact 0.59: Tecna struggles with no gadgets to help her, causing her to wear a bucket on her head and attempt to use a broom.
  Fact 0.60: Musa, Stella and Bloom have a water fight, wasting their time, energy and supplies.
  Fact 0.61: To make the punishment lighter, the girls secretly invite the boys from Redfountain over after everyone has left.
  Fact 0.62: The girls claim they are throwing an all-night party.
  Fact 0.63: The Trix use the opportunity to sneak into a near-empty Alfea to find the real source of the Dragon Flame.
  Fact 0.64: The boys arrive and learn they will be working as janitors.
  Fact 0.65: The boys still play music as they work.
  Fact 0.66: The Trix teleport to Alfea and summon the vacuums to guide them towards the Dragon Flame.
  Fact 0.67: The Trix distract the gang by summoning a monster.
  Fact 0.68: The Winx and the Specialists meet the distraction.
  Fact 0.69: The boys try to fight with their weapons but are quickly knocked aside.
  Fact 0.70: The Winx, despite having no magic, outsmart the beast by using floor cleaner.
  Fact 0.71: The Trix are unable to find the Dragon Flame and depart to Cloudtower, unseen by anyone.
  Fact 0.72: The Specialists head back to Redfountain.
  Fact 0.73: The next morning, Faragonda sees the damage and hears the story from the Winx.
  Fact 0.74: As a reward for defeating an adversary using only wits and resourcefulness, the Winx's powers are returned to them.
  Fact 0.75: Episode 8, 'La festa della rosa', has the RAI English title 'A Friendship Sundered' and the 4Kids English title 'The Day of the Rose'.
  Fact 0.76: Episode 8 aired in Italy on 13 February 2004 and in America on 7 August 2004.
  Fact 0.77: During the Rose Festival, Bloom and Riven unwittingly fall into a trap by the Trix.
  Fact 0.78: The Trix's trap is meant to divide the close relationship between the Specialists and the Winx.
  Fact 0.79: Riven thinks Darcy saved him in a racing crash.
  Fact 0.80: Riven blames Bloom for what happened in the racing crash.
  Fact 0.81: Riven gets mad at his friends for believing Bloom over him.
  Fact 0.82: Riven transfers out of the squad of Specialists along with Darcy.
  Fact 0.83: Episode 9, 'Il tradimento di Riven', has the RAI English title 'Betrayed!' and the 4Kids English title 'Spelled'.
  Fact 0.84: Episode 9 aired in Italy on 16 February 2004 and in America on 14 August 2004.
  Fact 0.85: There are hostilities between the Winx due to Stella's behavior.
  Fact 0.86: Musa's feelings for Riven are strained.
  Fact 0.87: In a fight with the Trix, the possessor of the Dragon's Flame is revealed to be Bloom.
  Fact 0.88: Episode 10, 'La fiamma del drago', has the RAI English title 'Bloom Tested' and the 4Kids English title 'Magical Reality Check'.
  Fact 0.89: Episode 10 aired in Italy on 18 February 2004 and in America on 21 August 2004.
  Fact 0.90: It is time for Bloom's magical midterm test in a virtual reality machine.
  Fact 0.91: The Trix mess with the computer so they can enter it.
  Fact 0.92: The Trix test Bloom to be sure she is indeed the one who possesses the Dragon Flame.
  Fact 0.93: Episode 11, 'Il regno delle ninfe', has the RAI English title 'The Monster and The Willow' and the 4Kids English title 'Junior League'.
  Fact 0.94: Episode 11 aired in Italy on 20 February 2004 and in America on 28 August 2004.
  Fact 0.95: Flora experiments with her plants to study for her test.
  Fact 0.96: Stella, whose clothes were torn apart by a plant, tells Flora to move the plants.
  Fact 0.97: Tecna, who was attacked by a plant, tells Flora to move the plants.
  Fact 0.98: Flora moves the plants to Black-Mud Swamp.
  Fact 0.99: Flora seeks help from the Water Nymphs in finding a special plant.
  Fact 0.100: The Water Nymphs tell the Winx about a monster that has been terrorizing them.
  Fact 0.101: The Winx decide to fight the monster.
  Fact 0.102: Episode 12, 'Miss Magix', aired in Italy on 23 February 2004 and in America on 4 September 2004.
  Fact 0.103: On the day before a big test, Stella enters a beauty contest.
  Fact 0.104: Lucy from Cloud Tower enters the beauty contest too, with help from the Trix.
  Fact 0.105: The Trix want to play a bad prank on Lucy by first making her pretty.
  Fact 0.106: The Trix plan to sabotage the performances of the other contestants.
  Fact 0.107: The Trix plan to break the spell on Lucy in front of everyone once she has earned the Miss Magix prize.
  Fact 0.108: In the end, Stella wins and keeps her promise to Bloom to study all night for the test the next morning.
  Fact 0.109: Stella makes a few mistakes on the test.
  Fact 0.110: Because Stella studied after the pageant, she passes the test.
  Fact 0.111: Episode 13, 'La figlia del fuoco', has the RAI English title 'A Great Secret Revealed' and the 4Kids English title 'Meant to Be'.
  Fact 0.112: Episode 13 aired in Italy on 25 February 2004 and in America on 11 September 2004.
  Fact 0.113: Bloom returns to Earth during spring break.
  Fact 0.114: Bloom discovers she can read people's auras.
  Fact 0.115: Bloom casts doubts on a pending business deal regarding her mother's flower shop.
  Fact 0.116: A vision was unlocked while Bloom was putting out a fire in her mother's flower shop.
  Fact 0.117: Bloom discovers that Mike found her as a baby while tackling a fire.
  Fact 0.118: Bloom is not Mike and Vanessa's biological daughter.
  Fact 0.119: Episode 14, 'Il segreto di Bloom', has the RAI English title 'Bloom's Dark Secret' and the 4Kids English title 'Witch Trap'.
  Fact 0.120: Episode 14 aired in Italy on 27 February 2004 and in America on 18 September 2004.
  Fact 0.121: Bloom's curiosity about her past and magical powers begins to interfere with her confidence.
  Fact 0.122: Bloom arranges to go to Cloud Tower with Brandon to seek answers.
  Fact 0.123: Bloom meets a kind witch named Mirta.
  Fact 0.124: Episode 15, 'Voci dal passato', has the RAI English title 'Honor Above All' and the 4Kids English title 'Pushing the Envelope'.
  Fact 0.125: Episode 15 aired in Italy on 1 March 2004 and in America on 25 September 2004.
  Fact 0.126: A pending test by Professor Wizgiz worries the Winx Club.
  Fact 0.127: Bloom accidentally finds the answers to the test.
  Fact 0.128: Episode 16, 'Il nemico nell'ombra', has the RAI English title 'Cold Spell' and the 4Kids English title 'The Nightmare Monster'.
  Fact 0.129: Episode 16 aired in Italy on 3 March 2004 and in America on 2 October 2004.
  Fact 0.130: In another attempt to harness the power of the Dragon's Flame, the Trix send a nightmare monster.
  Fact 0.131: The nightmare monster terrorizes the dreams of the Winx.
  Fact 0.132: Episode 17, 'Il segreto di Brandon', has the RAI English title 'Secrets Within Secrets' and the 4Kids English title 'Royal Heartbreak'.
  Fact 0.133: Episode 17 aired in Italy on 5 March 2004 and in America on 9 October 2004.
  Fact 0.134: During festivities at Redfountain, Bloom encounters Princess Diaspro.
  Fact 0.135: Princess Diaspro claims she is betrothed to Brandon, whom she keeps calling Sky.
  Fact 0.136: Bloom finds out that Sky and Brandon switched identities.
  Fact 0.137: Sky and Brandon switched identities because 'Sky' wanted to live a normal life for once.
  Fact 0.138: Episode 18, 'Addio Magix!', has the RAI English title 'The Font of Dragon Fire' and the 4Kids English title 'Senior Witches Go to Earth'.
  Fact 0.139: Episode 18 aired in Italy on 8 March 2004 and in America on 16 October 2004.
  Fact 0.140: Upset about the events at Redfountain, Bloom returns to Earth.
  Fact 0.141: The Trix take advantage of the situation and attack Bloom on Earth.
  Fact 0.142: The witches reveal to Bloom that she is the surviving heir to planet Domino (Sparks).
  Fact 0.143: The witches steal the Dragon Fire from Bloom.
  Fact 0.144: Episode 19, 'Attacco ad Alfea', has the RAI English title 'The Fall of Magix' and the 4Kids English title 'The Army of Decay'.
  Fact 0.145: Episode 19 aired in Italy on 10 March 2004 and in America on 23 October 2004.
  Fact 0.146: Bloom returns to Alfea following the events on Earth.
  Fact 0.147: The Trix take control of Cloud Tower.
  Fact 0.148: The Trix summon the Army of Decay to take control of Magix.
  Fact 0.149: Episode 20, 'La scomparsa di Bloom', has the RAI English title 'Mission to Domino' and the 4Kids English title 'Sparks of Hope'.
  Fact 0.150: Episode 20 aired in Italy on 12 March 2004 and in America on 30 October 2004.
  Fact 0.151: To counter the powerful magic possessed by the Trix, the Winx Club go to planet Domino.
  Fact 0.152: The Winx Club hope to find the Dragon's Flame on planet Domino.
  Fact 0.153: Redfountain is attacked by the Army of Decay.
  Fact 0.154: Episode 21, 'Trappola di ghiaccio', has the RAI English title 'The Crown of Dreams' and the 4Kids English title 'The Frozen Palace'.
  Fact 0.155: Episode 21 aired in Italy on 15 March 2004 and in America on 6 November 2004.
  Fact 0.156: In the ruins of Domino (Sparks), the Winx are attacked during their exploration.
  Fact 0.157: In Magix, the Trix destroy Redfountain.
  Fact 0.158: Episode 22, 'Il ritorno di Riven', has the RAI English title 'Storming Cloudtower' and the 4Kids English title 'Mission to Cloud Tower'.
  Fact 0.159: Episode 22 aired in Italy on 17 March 2004 and in America on 13 November 2004.
  Fact 0.160: The Army of Decay forces the retreat of the population to Alfea.
  Fact 0.161: The Winx go to Cloud Tower to retrieve the power of the Dragon's Flame from the Trix.
  Fact 0.162: Riven rejoins the Specialists.
  Fact 0.163: Episode 23, 'Fuga da Torrenuvola', has the RAI English title 'Power Play' and the 4Kids English title 'The Search for the Flame'.
  Fact 0.164: Episode 23 aired in Italy on 19 March 2004 and in America on 20 November 2004.
  Fact 0.165: The Trix torment the Winx for being unable to find the power of the Dragon's Flame on Domino (Sparks).
  Fact 0.166: The cadre and staff of Cloud Tower escape to Alfea.
  Fact 0.167: Episode 24, 'Il mistero del lago', has the RAI English title 'The Witches' Siege' and the 4Kids English title 'Battle for Alfea'.
  Fact 0.168: Episode 24 aired in Italy on 22 March 2004 and in America on 27 November 2004.
  Fact 0.169: The Army of Darkness launches an attack on Alfea.
  Fact 0.170: Bloom is guided to Lake Fortress of Light / Roccaluce by a mysterious voice.
  Fact 0.171: Episode 25, 'Il sonno di Magix', has the RAI English title 'The Ultimate Challenge' and the 4Kids English title 'The Great Witch Invasion'.
  Fact 0.172: Episode 25 aired in Italy on 24 March 2004 and in America on 4 December 2004.
  Fact 0.173: The first attack on Alfea fails.
  Fact 0.174: Bloom follows the spirit of her older sister Daphne.
  Fact 0.175: Bloom regains her Dragon Fire powers.
  Fact 0.176: The Trix lead the Army of Decay in a final attack on Alfea.
  Fact 0.177: Episode 26, 'Battaglia finale', has the RAI English title 'The Witches' Downfall' and the 4Kids English title 'Fire and Ice'.
  Fact 0.178: Episode 26 aired in Italy on 26 March 2004 and in America on 11 December 2004.
  Fact 0.179: The Army of Darkness approaches Alfea.
  Fact 0.180: The Trix seek to take complete control of the Magix Dimension.
  Fact 0.181: The Winx, except Bloom, take action to fend off the Trix.
  Fact 0.182: Alfea's students and teachers take action to fend off the Trix.
  Fact 0.183: They fend off the Trix to keep the Trix from completely destroying algae to the ground before the Trix use the powers of the Dragon.
  Fact 0.184: RC1 is the Italian title and the RAI English title of the next episode.
  Fact 0.185: The 4Kids English title of RC1 is 'Attack of the Senior Witches'.
  Fact 0.186: RC1 has no Italian air date.
  Fact 0.187: RC1 aired in America on 22 May 2004.
  Fact 0.188: RC1 is a clip show episode made by 4Kids Entertainment.
  Fact 0.189: RC1 features scenes from episodes 18, 19 and 20.
  Fact 0.190: The scenes in RC1 show the Trix attacking Alfea.
  Fact 0.191: RC1 serves as a sneak preview to the first season.

Retrieved items:
<item 1>
Winx Club (season 1)
Stella and Bloom call in the Specialists , a group of boys from Magix at Red Fountain , a school for boys , who capture the troll and defeat Knut . Sky ,
Brandon , Timmy , and Riven . The next morning , Bloom has agreed to go to Alfea . `` Benvenuti a Magix ! '' / `` Welcome to Magix ! '' `` More Than High School
'' 30 January 2004 ( 2004 - 01 - 30 ) 26 June 2004 Bloom arrives at Alfea , under the name Princess Varanda of Callisto , a student who had declined her
admission . She is introduced to her apartment mates , Musa , Tecna , and Flora . The girls then go for a day out in Magix City . While calling her parents ,
she spots Knut spying on her friends , and follows him . She learns that Knut is working for the Trix : three witches from the school of Cloud Tower named Icy ,
Darcy , and Stormy . After pitifully trying to defend herself , Bloom is captured by the Trix , but the other girls rescue her .
</item 1>

<item 2>
Winx Club (season 1)
10 10 `` La fiamma del drago '' / `` Bloom Tested '' `` Magical Reality Check '' 18 February 2004 ( 2004 - 02 - 18 ) 21 August 2004 It 's time for Bloom 's
magical midterm test in a virtual reality machine . The Trix mess with the computer so they can enter it and test her to be sure of Bloom is indeed the one who
possesses the Dragon Flame . 11 11 `` Il regno delle ninfe '' / `` The Monster and The Willow '' `` Junior League '' 20 February 2004 ( 2004 - 02 - 20 ) 28
August 2004 Flora experiments with her plants to study for her test . Stella ( who had her clothes torn apart by a plant ) and Tecna ( who was attacked by a
plant ) tell Flora to move the plants . She moves them to Black - Mud Swamp . Flora seeks help from the Water Nymphs in finding a special plant . The Water
Nymphs tell the Winx about a monster which has been terrorizing them and the Winx decide to fight it .
</item 2>

<item 3>
Winx Club (season 1)
The Winx go to Cloud Tower in attempt to retrieve the power of the Dragon 's Flame from the Trix . Riven rejoins the Specialists . 23 23 `` Fuga da Torrenuvola
'' / `` Power Play '' `` The Search for the Flame '' 19 March 2004 ( 2004 - 03 - 19 ) 20 November 2004 The Trix torment the Winx for being unable to find the
power of the Dragon 's Flame on Domino ( Sparks ) . The cadre and staff of Cloud Tower escape to Alfea . 24 24 `` Il mistero del lago '' / `` The Witches '
Siege '' `` Battle for Alfea '' 22 March 2004 ( 2004 - 03 - 22 ) 27 November 2004 The Army of Darkness launches an attack on Alfea . Bloom is guided to Lake
Fortress of Light / Roccaluce by a mysterious voice .
</item 3>

<item 4>
Winx Club (season 1)
Meanwhile , the Trix use a spell on the ring , hoping to access an extremely powerful magic known as the Dragon Flame , only to have their spell blow up in
their faces as the ring proves negative ! An infuriated Icy throws the ring away and plans to begin the search all over again . Back at Alfea , Bloom learns
more on the ring of Solaria , but also learns about the Dragon Flame . Bloom then turns to Faragonda for answers , who tells her that the Dragon Flame was the
energy of the Great Dragon , who created the magical universe and later rested on the planet Domino . That night , the Winx plan to infiltrate Cloud Tower to
retrieve Stella 's ring ( since she ca n't transform without it ) . Using the same secret tunnel the Trix used earlier , the girls sneak into Cloudtower without
a hitch while the Trix are out . After searching their room , Stella finds her ring , but the tunnel does n't reopen and the Winx are forced to find the main
exit without getting caught . While exploring , the Winx stumble upon Cloudtower 's archive which contains history on every person in the Magic dimension .
</item 4>

<item 5>
Winx Club (season 1)
Bloom is guided to Lake Fortress of Light / Roccaluce by a mysterious voice . 25 25 `` Il sonno di Magix '' / `` The Ultimate Challenge '' `` The Great Witch
Invasion '' 24 March 2004 ( 2004 - 03 - 24 ) 4 December 2004 The first attack on Alfea fails . Bloom follows the spirit of her older - sister Daphne and regains
her Dragon Fire powers . The Trix lead the Army of Decay in a final attack on Alfea . 26 26 `` Battaglia finale '' / `` The Witches ' Downfall '' `` Fire and
Ice '' 26 March 2004 ( 2004 - 03 - 26 ) 11 December 2004 As the Army of Darkness approaching Alfea and the Trix seeking to take complete control of the Magix
Dimension , the Winx , except Bloom and including Alfea 's students and teachers take action to fend off the Trix from completely destroying algae to the ground
before the Trix use the powers of the Dragon .
</item 5>

<item 6>
Winx Club (season 1)
12 12 `` Miss Magix '' 23 February 2004 ( 2004 - 02 - 23 ) 4 September 2004 On the day before a big test , Stella enters a beauty contest . Lucy from Cloud
Tower does too , with help from the Trix , who want to play a bad prank on Lucy by first making her pretty , sabotaging the performances of the other
contestants , and then breaking the spell in front of everyone once she has earned the Miss Magix prize . In the end , Stella wins and kept her promise to Bloom
, which was to study all night for the test the next morning . Although Stella makes a few mistakes but because she studied after the pageant , she passes . 13
13 `` La figlia del fuoco '' / `` A Great Secret Revealed '' `` Meant to Be '' 25 February 2004 ( 2004 - 02 - 25 ) 11 September 2004 Bloom returns to Earth
during spring break . She discovers she can read people 's auras , and she casts her doubts on a pending business deal regarding her mother 's flower shop .
</item 6>

<item 7>
Winx Club (season 1)
A curious Bloom spots a book with her name on it and tries to read more on her past , but quickly regrets it when it turns into a trap that alerts Headmistress
Griffin ! The Winx try to make a hasty escape , but Griffin sends Bako monsters to scare them out ! After using their magic to fight the monsters , the Winx are
led to a dead end . In a panic to destroy the last monster , Stella accidentally sets the room on fire ! As the Winx begin to suffocate , a mysterious voice
guides Bloom to an exit , allowing them to leave Cloudtower . Though the ring was recovered , the Winx are busted since Griffin already called Faragonda hours
ago . As punishment , Faragonda temporarily extracts all their powers . 7 7 `` A che servono gli amici ? ''
</item 7>

<item 8>
Winx Club (season 1)
7 7 `` A che servono gli amici ? '' / `` Friends in Need '' `` Grounded '' 11 February 2004 ( 2004 - 02 - 11 ) 31 July 2004 The Winx have lost all their magic
as punishment for sneaking into Cloudtower , but to make matters worse , Griselda tasks them with cleaning the entire school without their magic ( or technology
, much to Tecna 's dismay ) while the rest of the students and faculty go to a concert . Problems continue as Tecna struggles with no gadgets to help her ,
causing her to wear a bucket on her head and attempt to use a broom , while Musa , Stella and Bloom have a water fight , wasting their time , energy and
supplies . In order to make the punishment lighter , the girls secretly invite the boys from Redfountain over after everyone has left , claiming to be throwing
an all - night party . Meanwhile , the Trix use the opportunity to sneak into a near - empty Alfea to find the real source of the Dragon Flame .
</item 8>

<item 9>
Winx Club (season 1)
by 4Kids 5 . Contents ( hide ) 1 Episodes 2 Nickelodeon specials 3 Home media 4 References Episodes ( edit ) See also : List of Winx Club episodes No . overall
No. in season Italian Title / RAI English Title 4Kids English title Italian air date American air date `` Una Fata a Gardenia '' / `` An Unexpected Event '' ``
It Feels Like Magic '' 28 January 2004 ( 2004 - 01 - 28 ) 19 June 2004 While on summer vacation , Bloom , an ordinary 16 - year - old high school girl living on
Earth , encounters a battle between a 17 - year - old fairy named Stella and an ogre named Knut . As Stella 's magic scepter is stolen , Bloom intervenes ,
discovering that she has magical powers and manages to turn the tide . Stella invites Bloom to attend Alfea , a school for fairies , to fully master her new
powers . Knut returns with more ghouls and a troll , launching a surprise attack at Bloom 's home .
</item 9>

<item 10>
Winx Club (season 1)
Bloom accidentally finds the answers to the test . 16 16 `` Il nemico nell'ombra '' / `` Cold Spell '' `` The Nightmare Monster '' 3 March 2004 ( 2004 - 03 - 03
) 2 October 2004 In another attempt to harness the power of the Dragon 's Flame , the Trix send a nightmare monster to terrorise the dreams of the Winx . 17 17
`` Il segreto di Brandon '' / `` Secrets Within Secrets '' `` Royal Heartbreak '' 5 March 2004 ( 2004 - 03 - 05 ) 9 October 2004 During festivities at
Redfountain , Bloom encounters Princess Diaspro , who claims she is betrothed to Brandon , whom she keeps calling Sky . Bloom finds out that Sky and Brandon
switched identities , because `` Sky '' wanted to live a normal life for once . 18 18 `` Addio Magix ! ''
</item 10>

<item 11>
Winx Club (season 1)
8 8 `` La festa della rosa '' / `` A Friendship Sundered '' `` The Day of the Rose '' 13 February 2004 ( 2004 - 02 - 13 ) 7 August 2004 During the Rose Festival
, both Bloom and Riven unwittingly fall into a trap by the Trix to divide the close relationship between the Specialists and the Winx . In the end , Riven
thinks that Darcy has saved him in a racing crash and he blames Bloom for what happened then gets mad at his friends for believing Bloom over him and transfers
out of the squad of Specialists along with Darcy . 9 9 `` Il tradimento di Riven '' / `` Betrayed ! '' `` Spelled '' 16 February 2004 ( 2004 - 02 - 16 ) 14
August 2004 There are hostilities between the Winx due to Stella 's behavior , and Musa 's feelings for Riven are strained . In a fight with the Trix , the
possessor of the Dragon 's Flame is revealed to be Bloom .
</item 11>

<item 12>
Winx Club (season 1)
18 18 `` Addio Magix ! '' / `` The Font of Dragon Fire '' `` Senior Witches Go to Earth '' 8 March 2004 ( 2004 - 03 - 08 ) 16 October 2004 Upset about the
events at Redfountain , Bloom returns to Earth . The Trix take advantage of the situation and attack her on Earth . The witches reveal to Bloom that she is the
surviving heir to planet Domino ( Sparks ) , and they steal the Dragon Fire from her . 19 19 `` Attacco ad Alfea '' / `` The Fall of Magix '' `` The Army of
Decay '' 10 March 2004 ( 2004 - 03 - 10 ) 23 October 2004 Bloom returns to Alfea following the events on Earth . The Trix take control of Cloud Tower and summon
the Army of Decay to take control of Magix .
</item 12>

<item 13>
Winx Club (season 1)
They encounter the troll who is harassing some other Alfea fairies , and chase him off , however , the Trix find the troll and send him away . Although the Red
Fountain boys failed to deliver the troll , they remark they are starting to feel like a team . The Winx girls , although they finished last in their assignment
, are commended by their teachers for their helping others . 5 5 `` Appuntamento al buio '' / `` Date with Disaster '' `` Date with Disaster '' 6 February 2004
( 2004 - 02 - 06 ) 17 July 2004 While the Winx are on kitchen duty , Stella is invited on a date with Prince Sky ( Brandon ) at the brand - new Black Lagoon
restaurant and also asks for help on picking out an outfit . While selecting her attire , Stella decides not to wear the ring of Solaria and gives it to Bloom
for safekeeping ( believing she wo n't need her magic powers ) . The next morning , Stella starts acting completely different , becoming irritable and refusing
to say antything about last night .
</item 13>

<item 14>
Winx Club (season 1)
The girls transform , and quickly learn that the entire date was a plot by the Trix . They sent the fake invitation and kidnapped her to get her ring of Solaria
! However , when she did n't wear it , they sent Darcy disguised as Stella back to Alfea to find it . The Trix also reveal the real Stella trapped in magic
energy rings and force Bloom into an ultimatum ; hand over the ring or Icy will kill Stella . In the end , Bloom decides Stella is more important , transforms
out of fairy form and gives them the ring , while also beginning her role as the unofficial leader . 6 6 `` Missione a Torrenuvola '' / `` Mission at Cloudtower
'' `` Secret Guardian '' 9 February 2004 ( 2004 - 02 - 09 ) 24 July 2004 After returning to Alfea , Bloom researches the Ring of Solaria , hoping to find out
what made the Trix go to such lengths to get it .
</item 14>

<item 15>
Winx Club (season 1)
A vision was unlocked while putting out a fire in her mother 's flower shop . She also discovers that Mike found her as a baby while tackling a fire , meaning
Bloom 's not Mike and Vanessa 's biological daughter . 14 14 `` Il segreto di Bloom '' / `` Bloom 's Dark Secret '' `` Witch Trap '' 27 February 2004 ( 2004 -
02 - 27 ) 18 September 2004 Bloom 's curiosity about her past and magical powers begin to interfere with her confidence and she arranges to go to Cloud Tower
with Brandon to seek answers . Bloom meets a kind witch named Mirta . 15 15 `` Voci dal passato '' / `` Honor Above All '' `` Pushing the Envelope '' 1 March
2004 ( 2004 - 03 - 01 ) 25 September 2004 A pending test by Professor Wizgiz worries the Winx Club . Bloom accidentally finds the answers to the test .
</item 15>

<item 16>
Winx Club (season 1)
Bloom reveals her real name . When the girls are caught sneaking back into school , Bloom confesses her real name to Headmistress Faragonda and discipline head
Griselda , but Faragonda forgives her transgression and lets her attend the school . The girls agree on Bloom 's name for their group : The Winx . `` L'anello
di Stella '' / `` Alfea College for Fairies '' `` Save the First Dance '' 2 February 2004 ( 2004 - 02 - 02 ) 3 July 2004 Alfea and the neighboring boys school ,
Red Fountain , prepare for a ball to begin the school year . However , Headmistress Griffon of Cloudtower plans to spoil the ball as revenge for being excluded
. She picks The Trix 's suggestion of replacing the magic egg gifts with snake - rat eggs . While Bloom prepares her dress for the ball , she spots the Trix
casting a spell on the eggs , so she tells her friends , and they reverse the spell in time for the ball .
</item 16>

<item 17>
List of Marvel Comics characters: B
When separated from the blade , he can sense its presence and instantaneously teleport to its location . The ebony blade could slice through anything and ,
previously , would curse its wielder with petrification if its wielder used the blade to draw blood . When he wielded Proctor 's sword , the Bloodwraith and
Valinor appeared much more skeletal and could channel powerful blasts through the sword . When powered by the Slorenian souls , Bloodwraith became composed of
an energy unknown to man , and both he and the sword grew to gigantic size . Astrid Bloom ( edit ) Astrid Bloom is a fictional mutant in the Marvel Comics
Universe . She was created by Karl Bollers & Carlo Pagulayan , and first appeared in Emma Frost # 14 . Astrid Bloom was a college friend of Emma Frost and also
a telepath . She began to school the then - inexperienced Emma in the more technical applications of her telepathic powers . Bloom claimed that after her father
died , her mother remarried and favored Astrid 's half - sister Yvonne over her , later sending her away after learning of her powers .
</item 17>

<item 18>
Winx Club (season 1)
During classes , Bloom notices that Stella is absent and goes back to their dorm to check , only to find Stella has torn the room apart ! An enraged Stella
begins asks Bloom where her ring is , and eventually blasts her when she does n't say . Stella then suddenly vanishes , leaving the other four to find Prince
Sky at Redfountain for information . To their shock , Sky says he worked out all night and he never wrote the invitation . The Winx then decide to find the
Black Lagoon , only it does n't show up on Tecna 's map , and no one in the city seems to know where it is . Just as Musa is ready to quit , a strange man gives
them the exact location . The girls find a beautiful restaurant on the edge of town , though Flora finds it strange how the gorgeous tree feels dead . She
quickly reveals that an illusion has been cast ; revealing a run - down shack . The Winx venture inside and find Stella who begins attacking them ! The girls
transform , and quickly learn that the entire date was a plot by the Trix .
</item 18>

<item 19>
List of Marvel Comics characters: B
It is unknown how long she remained in that state , and whether she retained or lost her mutant abilities after the M - Day . Bloom 's legacy however , was to
leave a lasting impression upon Emma that baseline humans ( and even non-telepathic mutants ) were little more than `` soulless meat puppets '' , who existed
for the sole purpose of the amusement of those capable of controlling them . The Emma Frost comic series ends with an ambulance carrying the comatose Astrid
into the distance ; with Emma staring on , while casually listening to the background thoughts of others in attendance , and thinking that Astrid was right
about all non-telepaths after all . Had the series continued , it was this event that would have eventually set in motion the events that would see Emma rise to
power as both the head of Frost Industries , and as White Queen of the Hellfire club . Astrid Bloom is a mutant with various telepathic abilities . She can read
minds and project her thoughts into the minds of others .
</item 19>

<item 20>
Winx Club (season 1)
Later Bloom spots the Trix trying to steal Stella 's ring , and tries to fight them off , transforming in a fairy for the first time . Although the Trix are
able to escape , the other Winx girls inform Bloom that Stella 's ring is safe and that they swapped the contents of the case with a baby duck ( Pepe ) that
bonds with Icy . `` La palude di Melmamora '' / `` The Black - Mud Swamp '' `` The Voice of Nature '' 4 February 2004 ( 2004 - 02 - 04 ) 10 July 2004 As part of
Professor Palladium 's field trip , the class must navigate the Black - Mud Swamp to reach a clearing in the Gloomy - Wood Forest by listening to nature and
without using any magic . The boys from Red Fountain are transporting a troll prisoner but the Trix cause their aircraft to crash land , and the troll is freed
. The Winx and the Red Fountain boys end up meeting in the swamp , and must work together , despite their differences , to find their way out .
</item 20>
=== END ITEM id=f5b18b3cfe4b7042 ===

=== ITEM id=e071080560cf37a7 ===
Gold sentences and facts:
Sentence 0: No . overall No. in season Title Directed by Written by Original air date Prod . code U.S. viewers ( millions ) 107 `` Watch Me '' Jann Turner Shonda Rhimes October 5 , 2017 ( 2017 - 10 - 05 ) 701 5.52 108 `` Pressing the Flesh '' Tony Goldwyn Matt Byrne October 12 , 2017 ( 2017 - 10 - 12 ) 702 5.00 109 `` Day 101 '' Scott Foley Zahir McGhee October 19 , 2017 ( 2017 - 10 - 19 ) 703 4.70 110 `` Lost Girls '' Nicole Rubio Ameni Rozsa & Austin Guzman October 26 , 2017 ( 2017 - 10 - 26 ) 704 4.88 111 5 `` Adventures in Babysitting '' Oliver Bokelberg Serveriano Canales & Tia Napolitano November 2 , 2017 ( 2017 - 11 - 02 ) 705 4.89 112 6 `` Vampires and Bloodsuckers '' Jann Turner Chris Van Dusen & Tia Napolitano November 9 , 2017 ( 2017 - 11 - 09 ) 706 5.00 113 7 `` Something Borrowed '' Sharat Raju Mark Fish November 16 , 2017 ( 2017 - 11 - 16 ) 707 4.97 114 8 `` Robin '' Daryn Okada Juan Carlos Fernandez January 18 , 2018 ( 2018 - 01 - 18 ) 709 5.17 115 9 `` Good People '' Nzingha Stewart Shonda Rhimes , Jess Brownell & Nicholas Nardini January 25 , 2018 ( 2018 - 01 - 25 ) 708 TBD 116 10 `` The People v. Olivia Pope '' TBA TBA February 1 , 2018 ( 2018 - 02 - 01 ) 710 TBD 117 11 `` Army of One '' TBA TBA February 8 , 2018 ( 2018 - 02 - 08 ) 711 TBD 118 12 TBA TBA TBA March 1 , 2018 ( 2018 - 03 - 01 ) TBA TBD
  Fact 0.0: Episode 107 overall is titled 'Watch Me'.
  Fact 0.1: Episode 107 overall was directed by Jann Turner.
  Fact 0.2: Episode 107 overall was written by Shonda Rhimes.
  Fact 0.3: Episode 107 overall originally aired on October 5, 2017.
  Fact 0.4: Episode 107 overall has production code 701.
  Fact 0.5: Episode 107 overall had 5.52 million U.S. viewers.
  Fact 0.6: Episode 108 overall is titled 'Pressing the Flesh'.
  Fact 0.7: Episode 108 overall was directed by Tony Goldwyn.
  Fact 0.8: Episode 108 overall was written by Matt Byrne.
  Fact 0.9: Episode 108 overall originally aired on October 12, 2017.
  Fact 0.10: Episode 108 overall has production code 702.
  Fact 0.11: Episode 108 overall had 5.00 million U.S. viewers.
  Fact 0.12: Episode 109 overall is titled 'Day 101'.
  Fact 0.13: Episode 109 overall was directed by Scott Foley.
  Fact 0.14: Episode 109 overall was written by Zahir McGhee.
  Fact 0.15: Episode 109 overall originally aired on October 19, 2017.
  Fact 0.16: Episode 109 overall has production code 703.
  Fact 0.17: Episode 109 overall had 4.70 million U.S. viewers.
  Fact 0.18: Episode 110 overall is titled 'Lost Girls'.
  Fact 0.19: Episode 110 overall was directed by Nicole Rubio.
  Fact 0.20: Episode 110 overall was written by Ameni Rozsa and Austin Guzman.
  Fact 0.21: Episode 110 overall originally aired on October 26, 2017.
  Fact 0.22: Episode 110 overall has production code 704.
  Fact 0.23: Episode 110 overall had 4.88 million U.S. viewers.
  Fact 0.24: Episode 111 overall is episode 5 of its season and is titled 'Adventures in Babysitting'.
  Fact 0.25: Episode 111 overall was directed by Oliver Bokelberg.
  Fact 0.26: Episode 111 overall was written by Serveriano Canales and Tia Napolitano.
  Fact 0.27: Episode 111 overall originally aired on November 2, 2017.
  Fact 0.28: Episode 111 overall has production code 705.
  Fact 0.29: Episode 111 overall had 4.89 million U.S. viewers.
  Fact 0.30: Episode 112 overall is episode 6 of its season and is titled 'Vampires and Bloodsuckers'.
  Fact 0.31: Episode 112 overall was directed by Jann Turner.
  Fact 0.32: Episode 112 overall was written by Chris Van Dusen and Tia Napolitano.
  Fact 0.33: Episode 112 overall originally aired on November 9, 2017.
  Fact 0.34: Episode 112 overall has production code 706.
  Fact 0.35: Episode 112 overall had 5.00 million U.S. viewers.
  Fact 0.36: Episode 113 overall is episode 7 of its season and is titled 'Something Borrowed'.
  Fact 0.37: Episode 113 overall was directed by Sharat Raju.
  Fact 0.38: Episode 113 overall was written by Mark Fish.
  Fact 0.39: Episode 113 overall originally aired on November 16, 2017.
  Fact 0.40: Episode 113 overall has production code 707.
  Fact 0.41: Episode 113 overall had 4.97 million U.S. viewers.
  Fact 0.42: Episode 114 overall is episode 8 of its season and is titled 'Robin'.
  Fact 0.43: Episode 114 overall was directed by Daryn Okada.
  Fact 0.44: Episode 114 overall was written by Juan Carlos Fernandez.
  Fact 0.45: Episode 114 overall originally aired on January 18, 2018.
  Fact 0.46: Episode 114 overall has production code 709.
  Fact 0.47: Episode 114 overall had 5.17 million U.S. viewers.
  Fact 0.48: Episode 115 overall is episode 9 of its season and is titled 'Good People'.
  Fact 0.49: Episode 115 overall was directed by Nzingha Stewart.
  Fact 0.50: Episode 115 overall was written by Shonda Rhimes, Jess Brownell and Nicholas Nardini.
  Fact 0.51: Episode 115 overall originally aired on January 25, 2018.
  Fact 0.52: Episode 115 overall has production code 708.
  Fact 0.53: Episode 115 overall has U.S. viewership listed as TBD.
  Fact 0.54: Episode 116 overall is episode 10 of its season and is titled 'The People v. Olivia Pope'.
  Fact 0.55: Episode 116 overall has its director listed as TBA.
  Fact 0.56: Episode 116 overall has its writer listed as TBA.
  Fact 0.57: Episode 116 overall originally aired on February 1, 2018.
  Fact 0.58: Episode 116 overall has production code 710.
  Fact 0.59: Episode 116 overall has U.S. viewership listed as TBD.
  Fact 0.60: Episode 117 overall is episode 11 of its season and is titled 'Army of One'.
  Fact 0.61: Episode 117 overall has its director listed as TBA.
  Fact 0.62: Episode 117 overall has its writer listed as TBA.
  Fact 0.63: Episode 117 overall originally aired on February 8, 2018.
  Fact 0.64: Episode 117 overall has production code 711.
  Fact 0.65: Episode 117 overall has U.S. viewership listed as TBD.
  Fact 0.66: Episode 118 overall is episode 12 of its season.
  Fact 0.67: Episode 118 overall has its title, director, and writer listed as TBA.
  Fact 0.68: Episode 118 overall originally aired on March 1, 2018.
  Fact 0.69: Episode 118 overall has its production code listed as TBA.
  Fact 0.70: Episode 118 overall has U.S. viewership listed as TBD.
Sentence 1: 116 10 `` The People v. Olivia Pope '' TBA TBA February 1 , 2018 ( 2018 - 02 - 01 ) 710 TBD
  Fact 1.0: Episode 116 overall is episode 10 of its season and is titled 'The People v. Olivia Pope'.
  Fact 1.1: Episode 116 overall has its director listed as TBA.
  Fact 1.2: Episode 116 overall has its writer listed as TBA.
  Fact 1.3: Episode 116 overall originally aired on February 1, 2018.
  Fact 1.4: Episode 116 overall has production code 710.
  Fact 1.5: Episode 116 overall has U.S. viewership listed as TBD.

Retrieved items:
<item 1>
List of Scandal episodes
2017 ( 2017 - 03 - 16 ) 605 5.63 97 7 `` A Traitor Among Us '' Tom Verica Alison Schapker March 23 , 2017 ( 2017 - 03 - 23 ) 607 5.40 98 8 `` A Stomach for
Blood '' Oliver Bokelberg Severiano Canales March 30 , 2017 ( 2017 - 03 - 30 ) 608 6.57 99 9 `` Dead in the Water '' Nicole Rubio Michelle Lirtzman April 6 ,
2017 ( 2017 - 04 - 06 ) 609 5.10 100 10 `` The Decision '' Sharat Raju Johanna Lee April 13 , 2017 ( 2017 - 04 - 13 ) 610 5.35 101 11 `` Trojan Horse '' Jann
Turner Jess Brownell & Nicholas Nardini April 20 , 2017 ( 2017 - 04 - 20 ) 611 5.
</item 1>

<item 2>
List of Scandal episodes
2014 ( 2014 - 10 - 16 ) 404A 9.90 52 5 `` The Key '' Paul McCrane Chris Van Dusen October 23 , 2014 ( 2014 - 10 - 23 ) 404B 9.98 53 6 `` An Innocent Man ''
Jeannot Szwarc Zahir McGhee October 30 , 2014 ( 2014 - 10 - 30 ) 405 9.32 54 7 `` Baby Made a Mess '' Oliver Bokelberg Jenna Bans November 6 , 2014 ( 2014 - 11
- 06 ) 406 9.82 55 8 `` The Last Supper '' Julie Anne Robinson Allan Heinberg November 13 , 2014 ( 2014 - 11 - 13 ) 407 10.05 56 9 `` Where the Sun Do n't Shine
'' Tony Goldwyn Mark Wilding November 20 , 2014 ( 2014 - 11 - 20 ) 408 10.14 57 10 `` Run '' Tom Verica Shonda Rhimes January 29 ,
</item 2>

<item 3>
List of Scandal episodes
2015 ( 2015 - 10 - 01 ) 502 9.12 72 `` Paris is Burning '' Jann Turner Matt Byrne October 8 , 2015 ( 2015 - 10 - 08 ) 503 8.76 73 `` Dog - Whistle Politics ''
Zetna Fuentes Mark Fish October 15 , 2015 ( 2015 - 10 - 15 ) 504 8.06 74 5 `` You Got Served '' Kevin Bray Zahir McGhee October 22 , 2015 ( 2015 - 10 - 22 ) 505
8.28 75 6 `` Get Out of Jail , Free '' Chandra Wilson Chris Van Dusen October 29 , 2015 ( 2015 - 10 - 29 ) 506 7.80 76 7 `` Even the Devil Deserves a Second
Chance '' Oliver Bokelberg Raamla Mohamed November 5 , 2015 ( 2015 - 11 - 05 ) 507 8.03 77 8 `` Rasputin '' John Terlesky Paul William Davies November 12 ,
</item 3>

<item 4>
List of Scandal episodes
2013 ( 2013 - 03 - 21 ) 216 8.51 24 17 `` Snake in the Garden '' Ron Underwood Raamla Mohamed March 28 , 2013 ( 2013 - 03 - 28 ) 217 7.97 25 18 `` Molly , You
in Danger , Girl '' Tom Verica Chris Van Dusen April 4 , 2013 ( 2013 - 04 - 04 ) 218 8.04 26 19 `` Seven Fifty - Two '' Allison Liddi - Brown Mark Fish April 25
, 2013 ( 2013 - 04 - 25 ) 219 7.90 27 20 `` A Woman Scorned '' Tony Goldwyn Zahir McGhee May 2 , 2013 ( 2013 - 05 - 02 ) 220 8.07 28 21 `` Any Questions ? ''
</item 4>

<item 5>
List of Scandal episodes
2014 ( 2014 - 03 - 13 ) 313 8.22 43 14 `` Kiss Kiss Bang Bang '' Paul McCrane Mark Fish March 20 , 2014 ( 2014 - 03 - 20 ) 314 9.08 44 15 `` Mama Said Knock You
Out '' Tony Goldwyn Zahir McGhee March 27 , 2014 ( 2014 - 03 - 27 ) 315 9.01 45 16 `` The Fluffer '' Jeannot Szwarc Chris Van Dusen & Raamla Mohamed April 3 ,
2014 ( 2014 - 04 - 03 ) 316 9.13 46 17 `` Flesh and Blood '' Debbie Allen Severiano Canales & Miguel Nolla April 10 , 2014 ( 2014 - 04 - 10 ) 317 9.23 47 18 ``
The Price of Free and Fair Elections '' Tom Verica Shonda Rhimes & Mark Wilding April 17 , 2014 ( 2014 - 04 - 17 ) 318 10.
</item 5>

<item 6>
List of Scandal episodes
2017 ( 2017 - 10 - 26 ) 704 4.88 111 5 `` Adventures in Babysitting '' Oliver Bokelberg Serveriano Canales & Tia Napolitano November 2 , 2017 ( 2017 - 11 - 02 )
705 4.89 112 6 `` Vampires and Bloodsuckers '' Jann Turner Chris Van Dusen & Tia Napolitano November 9 , 2017 ( 2017 - 11 - 09 ) 706 5.00 113 7 `` Something
Borrowed '' Sharat Raju Mark Fish November 16 , 2017 ( 2017 - 11 - 16 ) 707 4.97 114 8 `` Robin '' Daryn Okada Juan Carlos Fernandez January 18 , 2018 ( 2018 -
01 - 18 ) 709 5.17 115 9 `` Good People '' Nzingha Stewart Shonda Rhimes , Jess Brownell & Nicholas Nardini January 25 ,
</item 6>

<item 7>
List of Scandal episodes
2012 ( 2012 - 11 - 08 ) 205 6.06 13 6 `` Spies Like Us '' Bethany Rooney Chris Van Dusen November 15 , 2012 ( 2012 - 11 - 15 ) 206 6.02 14 7 `` Defiance '' Tom
Verica Peter Noah November 29 , 2012 ( 2012 - 11 - 29 ) 207 6.64 15 8 `` Happy Birthday , Mr. President '' Oliver Bokelberg Shonda Rhimes December 6 , 2012 (
2012 - 12 - 06 ) 208 7.39 16 9 `` Blown Away '' Jessica Yu Mark Wilding December 13 , 2012 ( 2012 - 12 - 13 ) 209 7.14 17 10 `` One for the Dog '' Steve Robin
Heather Mitchell January 10 , 2013 ( 2013 - 01 - 10 ) 210 8.37 18 11 `` A Criminal , a Whore ,
</item 7>

<item 8>
List of Scandal episodes
2017 ( 2017 - 04 - 20 ) 611 5.11 102 12 `` Mercy '' Nzingha Stewart Severiano Canales & Ameni Rozsa April 27 , 2017 ( 2017 - 04 - 27 ) 612 5.29 103 13 `` The
Box '' Steph Green Raamla Mohamed & Austin Guzman May 4 , 2017 ( 2017 - 05 - 04 ) 613 5.15 104 14 `` Head Games '' Zetna Fuentes Chris Van Dusen & Juan Carlos
Fernandez May 11 , 2017 ( 2017 - 05 - 11 ) 614 5.10 105 15 `` Tick Tock '' Salli Richardson - Whitfield Zahir McGhee & Michelle Lirtzman May 18 , 2017 ( 2017 -
05 - 18 ) 615 5.23 106 16 `` Transfer of Power '' Tony Goldwyn Matt Byrne & Mark Fish May 18 , 2017 ( 2017 - 05 - 18 ) 616 5.
</item 8>

<item 9>
List of Scandal episodes
2016 ( 2016 - 03 - 10 ) 512 5.97 83 14 `` I See You '' Paris Barclay Matt Byrne March 17 , 2016 ( 2016 - 03 - 17 ) 513 6.31 84 15 `` Pencils Down '' Regina King
Chris Van Dusen March 24 , 2016 ( 2016 - 03 - 24 ) 514 6.15 85 16 `` The Miseducation of Susan Ross '' Scott Foley Raamla Mohamed March 31 , 2016 ( 2016 - 03 -
31 ) 516 6.44 86 17 `` Thwack ! ''
</item 9>

<item 10>
List of Scandal episodes
37 18 11 `` A Criminal , a Whore , an Idiot and a Liar '' Stephen Cragg Mark Fish January 17 , 2013 ( 2013 - 01 - 17 ) 211 7.93 19 12 `` Truth or Consequences
'' Jeannot Szwarc Peter Noah January 31 , 2013 ( 2013 - 01 - 31 ) 212 8.09 20 13 `` Nobody Likes Babies '' Tom Verica Mark Wilding February 7 , 2013 ( 2013 - 02
- 07 ) 213 8.14 21 14 `` Whiskey Tango Foxtrot '' Mark Tinker Matt Byrne February 14 , 2013 ( 2013 - 02 - 14 ) 214 8.02 22 15 `` Boom Goes the Dynamite '' Randy
Zisk Jenna Bans February 21 , 2013 ( 2013 - 02 - 21 ) 215 7.68 23 16 `` Top of the Hour '' Steve Robin Heather Mitchell March 21 , 2013 ( 2013 - 03 - 21 ) 216
8.
</item 10>
=== END ITEM id=e071080560cf37a7 ===

=== ITEM id=1188ca36f179e5b1 ===
Gold sentences and facts:
Sentence 0: Summer Magic is a 1963 Walt Disney Productions film starring Hayley Mills, Burl Ives, and Dorothy McGuire in a story about a Boston widow and her children taking up residence in a small town in Maine.
  Fact 0.0: Summer Magic is a 1963 Walt Disney Productions film.
  Fact 0.1: Summer Magic stars Hayley Mills.
  Fact 0.2: Summer Magic stars Burl Ives.
  Fact 0.3: Summer Magic stars Dorothy McGuire.
  Fact 0.4: Summer Magic is a story about a Boston widow and her children.
  Fact 0.5: In Summer Magic, the Boston widow and her children take up residence in a small town in Maine.
Sentence 1: Around the World in 80 Days is a 2004 American action-adventure comedy family film based on Jules Verne's novel of the same name.
  Fact 1.0: Around the World in 80 Days is a 2004 American film.
  Fact 1.1: Around the World in 80 Days is an action-adventure comedy family film.
  Fact 1.2: Around the World in 80 Days is based on Jules Verne's novel of the same name.

Retrieved items:
<item 1>
People Who Travel (1938 German-language film)
Travelling People (German:Fahrendes Volk) is a 1938 German drama film directed by Jacques Feyder and starring Hans Albers, Françoise Rosay and Camilla Horn.

 It is a circus film.

 It premiered in Hamburg on 1 July 1938.

 A Separate French-language version "People Who Travel" ("Les gens du voyage") was also released.

 While it was also directed by Feyder and starred Rosay, the rest of the cast were different.
</item 1>

<item 2>
Love Begins at 20
Love Begins at 20 is a 1936 American comedy film directed by Frank McDonald and written by Dalton Trumbo and Tom Reed, based on the 1929 play "Broken Dishes" by
Martin Flavin.

 The film stars Hugh Herbert, Patricia Ellis, Warren Hull, Hobart Cavanaugh, Dorothy Vaughan and Clarence Wilson.

 The film was released by Warner Bros. on August 22, 1936.
</item 2>

<item 3>
Around the World (1956 song)
"Around the World" was the theme tune from the 1956 movie "Around the World in 80 Days" In the film, only an instrumental version of the song appeared, although
the vocal version has become by far the better known one.

 The song was written by Harold Adamson and Victor Young; Young died in 1956, several weeks after the film's release and he received the Academy Award for Best
Music, Scoring of a Dramatic or Comedy Picture posthumously.

 Young's orchestral version was a #13 hit on the Billboard charts in 1957.

 The recording by Bing Crosby was the B-side of the Victor Young version in 1957, on Festival SP45-1274 in Australia, and was a joint charting success.
</item 3>

<item 4>
Summer Holiday (1963 film)
Summer Holiday is a British CinemaScope and Technicolor musical film featuring singer Cliff Richard.

 The film was directed by Peter Yates (his debut), produced by Kenneth Harper.

 The original screenplay was written by Peter Myers and Ronald Cass (who also wrote most of the song numbers and lyrics).

 The cast includes Lauri Peters, Melvyn Hayes, Teddy Green, Jeremy Bulloch, Una Stubbs, Pamela Hart, Jacqueline Daryl, Lionel Murton, Madge Ryan, David Kossoff,
Nicholas Phipps, Ron Moody and The Shadows.

 Herbert Ross choreographed the musical numbers.
</item 4>

<item 5>
The Good Old Days (film)
The Good Old Days is a 1939 British comedy film directed by Roy William Neill.

 Written by Austin Melford and John Dighton based on a story by Ralph Smart, it stars Max Miller, Hal Walters and Kathleen Gibson.

 The film tells the story of group of entertainers struggling to obtain permission to perform at a tavern in 1840.
</item 5>

<item 6>
James Poe
James Poe (October 4, 1921 – January 24, 1980) was an American film and television screenwriter.

 He is best known for his work on the movies "Around the World in 80 Days" for which he jointly won an Academy Award in 1956, "Cat on a Hot Tin Roof", "Summer
and Smoke", "Lilies of the Field", and "They Shoot Horses, Don't They?

".
</item 6>

<item 7>
Day at the Circus (1901 film)
Day at the Circus is a 1901 American silent film produced and distributed by Edison Manufacturing Company and directed by Edwin S. Porter.

 It depicts a parade of the Great Forepaugh and Sells Bros.

 Combined Circus followed by a horse race in the tent.

 It was one of many early silent film documentaries depicting circuses, which historian Katherine H. Adams said, "The circus' emphasis on movement and quick
transition, as well as its lack of dialogue, made it a perfect subject matter for silent film."
</item 7>

<item 8>
Michael Palin: Around the World in 80 Days
Around the World in 80 Days is a 7-part BBC television travel series first broadcast on BBC1 in 1989.

 It was presented by comedian and actor Michael Palin.

 The show was inspired by Jules Verne's classic novel "Around the World in Eighty Days", in which a character named Phileas Fogg accepts a wager to
circumnavigate the globe in eighty days or less.

 Palin was given the same deadline, and not allowed to use aircraft, which did not exist in Jules Verne's time and would make completing the journey far too
easy.

 He followed Phileas Fogg's route as closely as possible.

 Along the way he commented on the sights and cultures he encountered.

 Palin encountered several setbacks during his voyage, partly because he travelled with a five-person film crew, who are collectively named after Passepartout,
Phileas Fogg's manservant.
</item 8>

<item 9>
West Side Story (film)
West Side Story is a 1961 American musical romantic drama film directed by Robert Wise and Jerome Robbins.

 The film is an adaptation of the 1957 Broadway musical of the same name, which in turn was inspired by William Shakespeare's play "Romeo and Juliet".

 It stars Natalie Wood, Richard Beymer, Russ Tamblyn, Rita Moreno, and George Chakiris, and was photographed by Daniel L. Fapp, A.S.C., in Super Panavision 70.

 Released on October 18, 1961 through United Artists, the film received high praise from critics and viewers, and became the second highest grossing film of the
year in the United States.

 The film was nominated for 11 Academy Awards and won 10, including Best Picture (as well as a special award for Robbins), becoming the record holder for the
most wins for a movie musical.
</item 9>

<item 10>
Managed Money
Managed Money is a 1934 short comedy film directed by Charles Lamont.

 The film stars Frank Coghlan Jr. and Shirley Temple.

 It was also known as "Frolics of Youth" and "Measured Money".

 This was the second film in which Temple starred as Mary Lou.

 The film tells the story of Sonny and Sid prospecting for gold to pay for their military academy education.

 Sonny's sister, Mary Lou stows away in the back of their car.

 Eventually, they meet an inventor who helps them financially.
</item 10>

<item 11>
Summer Magic
Summer Magic is a 1963 Walt Disney Productions film starring Hayley Mills, Burl Ives, and Dorothy McGuire in a story about a Boston widow and her children
taking up residence in a small town in Maine.

 The film was based on the novel "Mother Carey's Chickens" by Kate Douglas Wiggin and was directed by James Neilson.

 This was the fourth of six film Mills did for Disney, and the young actress received a Golden Globe nomination for her work here.
</item 11>

<item 12>
Around the World in 80 Days (1988 film)
Around the World in 80 Days is an Australian 48-minute direct-to-video animated film from Burbank Films Australia.

 It was originally released in 1988.

 The film is based on Jules Verne's classic French novel, "Around the World in 80 Days", first published in 1873, and was adapted by Leonard Lee.

 It was produced by Roz Phillips and featured original music by Simon Walker.

 The film imitated BRB Internacional's Spanish 1981 series, "La vuelta al mundo de Willy Fog", in its use of anthropomorphic animals in the human roles.

 The copyright in this film is now owned by Pulse Distribution and Entertainment and administered by digital rights management firm NuTech Digital.
</item 12>

<item 13>
Around the World in 80 Days (1956 film)
Around the World in 80 Days (sometimes spelled as Around the World in Eighty Days) is a 1956 American epic adventure-comedy film starring Cantinflas and David
Niven , produced by the Michael Todd Company and released by United Artists.
</item 13>

<item 14>
Around the World in Eighty Days
Around the World in Eighty Days (French: "Le tour du monde en quatre-vingts jours" ) is a classic adventure novel by the French writer Jules Verne, published in
1873.

 In the story, Phileas Fogg of London and his newly employed French valet Passepartout attempt to circumnavigate the world in 80 days on a £20,000 wager (the
approximate equivalent of £2 million in 2016) set by his friends at the Reform Club.

 It is one of Verne's most acclaimed works .
</item 14>

<item 15>
Around the World in 80 Days (2004 film)
Around the World in 80 Days is a 2004 American action-adventure comedy family film based on Jules Verne's novel of the same name.

 It stars Jackie Chan, Steve Coogan and Cécile de France.

 The film is set in 19th-century Britain and centers on Phileas Fogg (Steve Coogan), here reimagined as an eccentric inventor, and his efforts to circumnavigate
the globe in 80 days.

 During the trip, he is accompanied by his Chinese valet, Passepartout (Jackie Chan).

 For comedic reasons, the film intentionally deviated wildly from the novel and included a number of anachronistic elements.

 With production costs of about $110 million and estimated marketing costs of $30 million, it earned $24 million at the U.S. box office and $72 million
worldwide, making it a box office flop.

 It was Arnold Schwarzenegger's last film before he took a hiatus from acting to become Governor of California until 2010's "The Expendables".
</item 15>

<item 16>
The Exile (1947 film)
The Exile (1947) is a adventure romantic film directed by Max Ophüls, and produced, written by, and starring Douglas Fairbanks, Jr..

 Rita Corday (billed as "Paule Croset") played the romantic interest.

 According to Robert Osborne, the primary host of Turner Classic Movies, María Montez had a stipulation in her contract that she had to have top billing in any
film in which she appeared, so her name comes first in the opening credits, despite her secondary role.

 The movie is based on the novel "His Majesty, the King: A Romantic Love Chase of the Seventeenth Century" by Cosmo Hamilton.
</item 16>

<item 17>
A Boy Scout Around the World
A Boy Scout Around the World (Danish: "Jorden Rundt i 44 dage", literally: "Around the World in 44 Days") is a travel description published in October 1928 and
written by Danish Boy Scout and later actor Palle Huld at the age of 15 following his travel around the world in spring 1928.

 His trip was sponsored by a Danish newspaper and made on the occasion of the 100 birthday of Jules Verne a French author of adventure and science fiction.

 Palle Huld was chosen after having answered to an ad in the newspaper; applicants had to be boys, 15 years old, able to manage in English and German and of
good health.

 Like the characters in Jules Verne’s novel "Around the World in 80 days" he was only allowed to travel by land and sea, not by air.

 The travel (on first class) went from Denmark to Great Britain, across the Atlantic Ocean to Canada.

 From the American west coast he continued to Japan, China, Soviet Union, Poland, Germany and back to Denmark.
</item 17>

<item 18>
The Apple Dumpling Gang (film)
The Apple Dumpling Gang is a 1975 American comedy-western film produced by Walt Disney Productions about a slick gambler named Russell Donovan (Bill Bixby) who
is duped into taking care of a group of orphans who eventually strike gold during the California Gold Rush.
</item 18>

<item 19>
Magic Magic (2013 film)
Magic Magic is a 2013 American-Chilean psychological thriller film written and directed by Sebastián Silva and starring Juno Temple, Emily Browning, Michael
Cera, and Catalina Sandino Moreno.
</item 19>

<item 20>
General Crack
General Crack is a 1930 American Pre-Code part-talkie historical costume melodrama with Technicolor sequences which was directed by Alan Crosland and produced
and distributed by Warner Bros. It was filmed and premiered in 1929, and released early in 1930.

 It stars John Barrymore in his first full-length all-talking feature.

 The film would prove to be Crosland and Barrymore's last historical epic together.
</item 20>
=== END ITEM id=1188ca36f179e5b1 ===

=== ITEM id=2f8895c793235b17 ===
Gold sentences and facts:
Sentence 0: All black military pilots who trained in the United States trained at Moton Field , the Tuskegee Army Air Field , and were educated at Tuskegee University , located near Tuskegee , Alabama . The group included five Haitians from the Haitian Air Force , and one pilot from Trinidad. . It also included a Hispanic or Latino airman born in the Dominican Republic .
  Fact 0.0: All black military pilots who trained in the United States trained at Moton Field.
  Fact 0.1: All black military pilots who trained in the United States trained at the Tuskegee Army Air Field.
  Fact 0.2: All black military pilots who trained in the United States were educated at Tuskegee University.
  Fact 0.3: Tuskegee University is located near Tuskegee, Alabama.
  Fact 0.4: The group included five Haitians from the Haitian Air Force.
  Fact 0.5: The group included one pilot from Trinidad.
  Fact 0.6: The group included a Hispanic or Latino airman born in the Dominican Republic.

Retrieved items:
<item 1>
Tuskegee Airmen
Military Red Ball Express Strategic bombing during World War II Port Chicago disaster Walterboro Army Airfield training site and memorial Willa Brown Notes (
edit ) Jump up ^ U.S. state and local laws enacted between 1876 and 1965 that mandated de jure racial segregation in all public activities were collectively
known as the `` Jim Crow laws '' ; the name derivation from a contemporary pejorative for Black Americans . Jump up ^ `` Pursuit '' being the U.S. term for ``
fighter '' to May 1942 . Jump up ^ It may have been a lawsuit from a rejected candidate , that caused the USAAC to accept black applicants . Yancey Williams ,
an African American otherwise qualified for military pilot 's training , filed suit in the District Court in Washington , DC for admittance to training . He was
backed by the National Association of for the Advancement of Colored People . Jump up ^ The Coffey School of Aeronautics in Chicago was also considered .
Tuskegee 's already existent CPTP , ground school training facilities , availability of nearby Montgomery Field , and better flying weather certainly offered
some advantages .
</item 1>

<item 2>
Tuskegee Airmen
They segregated base facilities so thoroughly they even drew a line in the base theater and ordered separate seating by races . When the audience sat in random
patterns as part of `` Operation Checkerboard '' , the movie was halted to make men return to segregated seating . African - American officers petitioned base
Commanding Officer William Boyd for access to the only officer 's club on base . Lieutenant Milton Henry entered the club and personally demanded his club
rights ; he was court - martialed for this , and discharged . Subsequently , Colonel Boyd denied club rights to African - Americans although General Hunter
stepped in and promised a separate but equal club would be built for black airmen . The 477th was transferred to Godman Field , Kentucky before the club was
built . They had spent five months at Selfridge but found themselves on a base a fraction of Selfridge 's size , with no air - to - ground gunnery range , and
deteriorating runways that were too short for B - 25 landings . Colonel Selway took on the second role of commanding officer of Godman Field .
</item 2>

<item 3>
Tuskegee Airmen
Several of the Tuskegee Airmen had logged over 900 flight hours by this time . Nevertheless , by Colonel Selway 's fiat , they were trainees . Off - base was no
better ; many businesses in Seymour would not serve African - Americans . A local laundry would not wash their clothes , yet willingly laundered those of
captured German soldiers . In early April 1945 , the 118th Base Unit transferred in from Godman Field ; its African - American personnel held orders that
specified they were base cadre , not trainees . On 5 April , officers of the 477th peaceably tried to enter the whites - only Officer 's Club . Selway had been
tipped off by a phone call , and had the assistant provost marshal and base billeting manager stationed at the door to refuse the 477th officers entry . The
latter , a major , ordered them to leave , and took their names as a means of arresting them when they refused . It was the beginning of the Freeman Field
Mutiny .
</item 3>

<item 4>
Tuskegee Airmen
The red markings that distinguished the Tuskegee Airmen included red bands on the noses of P - 51s as well as a red rudder ; the P - 51B and D Mustangs flew
with similar color schemes , with red propeller spinners , yellow wing bands and all - red tail surfaces . The Tuskegee Airmen were the first African - American
military aviators in the United States Armed Forces . During World War II , black Americans in many U.S. states were still subject to the Jim Crow laws and the
American military was racially segregated , as was much of the federal government . The Tuskegee Airmen were subjected to discrimination , both within and
outside the army .
</item 4>

<item 5>
Tuskegee Airmen
Their missions took them over Italy and enemy occupied parts of central and southern Europe . Their operational aircraft were , in succession : Curtiss P - 40
Warhawk , Bell P - 39 Airacobra , Republic P - 47 Thunderbolt and North American P - 51 Mustang fighter aircraft . Tuskegee Airmen bomber units ( edit )
Formation ( edit ) With African - American fighter pilots being trained successfully , the Army Air Force now came under political pressure from the NAACP and
other civil rights organizations to organize a bomber unit . There could be no defensible argument that the quota of 100 African - American pilots in training
at one time , or 200 per year out of a total of 60,000 American aviation cadets in annual training , represented the service potential of 13 million African -
Americans . On 13 May 1943 , the 616th Bombardment Squadron was established as the initial subordinate squadron of the 477th Bombardment Group . The squadron
was activated on 1 July 1943 , only to be inactivated on 15 August 1943 .
</item 5>

<item 6>
Tuskegee Airmen
This was one of the earliest racially integrated courses in the U.S. Army . Seventeen flight surgeons served with the Tuskegee Airmen from 1941 - 49 . At that
time , the typical tour of duty for a U.S. Army flight surgeon was four years . Six of these physicians lived under field conditions during operations in North
Africa , Sicily , and Italy . The chief flight surgeon to the Tuskegee Airmen was Dr. Vance H. Marchbanks , Jr. , MD , a childhood friend of Benjamin Davis .
The accumulation of washed - out cadets at Tuskegee and the propensity of other commands to `` dump '' African - American personnel on the post exacerbated the
difficulties of administering Tuskegee . A shortage of jobs for them made these enlisted men a drag on Tuskegee 's housing and culinary departments . Trained
officers were also left idle , as the plan to shift African - American officers into command slots stalled , and white officers not only continued to hold
command , but were joined by additional white officers assigned to the post .
</item 6>

<item 7>
Tuskegee Airmen
The white population of Freeman Field was 250 officers and 600 enlisted men . Superimposed on it were 400 African - American officers and 2,500 enlisted men of
the 477th and its associated units . Freeman Field had a firing range , usable runways , and other amenities useful for training . African - American airmen
would work in proximity with white ones ; both would live in a public housing project adjacent to the base . Colonel Selway turned the non-commissioned officers
out of their club and turned it into a second officers club . He then classified all white personnel as cadre , and all African - Americans as trainees . One
officers club became the cadre 's club . The old Non-Commissioned Officers Club , promptly sarcastically dubbed `` Uncle Tom 's Cabin '' , became the trainee 's
officers club . At least four of the trainees had flown combat in Europe as fighter pilots , and had about four years in service . Four others had completed
training as pilots , bombardiers and navigators , and may have been the only triply qualified officers in the entire Air Corps .
</item 7>

<item 8>
Tuskegee Airmen
They formed the 332nd Fighter Group and the 477th Bombardment Group of the United States Army Air Forces . The name also applies to the navigators , bombardiers
, mechanics , instructors , crew chiefs , nurses , cooks and other support personnel . All black military pilots who trained in the United States trained at
Moton Field , the Tuskegee Army Air Field , and were educated at Tuskegee University , located near Tuskegee , Alabama . The group included five Haitians from
the Haitian Air Force , and one pilot from Trinidad. . It also included a Hispanic or Latino airman born in the Dominican Republic . Although the 477th
Bombardment Group trained with North American B - 25 Mitchell bombers , they never served in combat . The 99th Pursuit Squadron ( later , 99th Fighter Squadron
) was the first black flying squadron , and the first to deploy overseas ( to North Africa in April 1943 , and later to Sicily and Italy ) . The 332nd Fighter
Group , which originally included the 100th , 301st , and 302nd Fighter Squadrons , was the first black flying group .
</item 8>

<item 9>
Tuskegee Airmen
Coleman Young Incidents Freeman Field Mutiny Aircraft Bell P - 39 Airacobra Curtiss P - 40 Warhawk North American P - 51 Mustang Republic P - 47 Thunderbolt
Media Fictional films The Tuskegee Airmen ( 1995 ) Hart 's War ( 2002 ) Red Tails ( 2012 ) Documentaries Red Tail Reborn ( 2007 ) Flight of the Red Tail ( 2009
) Other Henry Browne , Farmer Wings for This Man `` Wingmen '' Legacy Red Tail Squadron Tuskegee Airmen , Inc Tuskegee University Tuskegee Airmen National
Historic Site Other Maycie Herrington Buford A. Johnson Noel F. Parrish See also African American military history Buffalo Soldier Golden Thirteen 366th
Infantry Regiment U.S. Army Black Panthers United States Colored Troops USAAF Fifteenth Air Force in World War II Stations Tunisia Bizerte Depienne Enfidaville
Massicault Oudna Pont du Fahs Sainte Marie du Zit Soliman Italy Amendola Bari Castelltuccio Cattolica Celone Cerignola Fano Foggia Gioia del Colle Grottaglie
</item 9>

<item 10>
Tuskegee Airmen
Census Bureau reported there were only 124 African - American pilots in the nation . The exclusionary policies failed dramatically when the Air Corps received
an abundance of applications from men who qualified , even under the restrictive requirements . Many of the applicants already had participated in the Civilian
Pilot Training Program , unveiled in late December 1938 ( CPTP ) . Tuskegee University had participated since 1939 . Testing ( edit ) This section does not cite
any sources . Please help improve this section by adding citations to reliable sources . Unsourced material may be challenged and removed . ( January 2017 ) (
Learn how and when to remove this template message ) The U.S. Army Air Corps had established the Psychological Research Unit 1 at Maxwell Army Air Field ,
Montgomery , Alabama , and other units around the country for aviation cadet training , which included the identification , selection , education , and training
of pilots , navigators , and bombardiers .
</item 10>

<item 11>
Tuskegee Airmen
One rationale behind the non-assignment of trained African - American officers was stated by the commanding officer of the Army Air Forces , General Henry ``
Hap '' Arnold : `` Negro pilots can not be used in our present Air Corps units since this would result in Negro officers serving over white enlisted men
creating an impossible social situation . '' Combat assignment ( edit ) Eight Tuskegee Airmen in front of a P - 40 fighter aircraft The 99th was finally
considered ready for combat duty by April 1943 . It shipped out of Tuskegee on 2 April , bound for North Africa , where it would join the 33rd Fighter Group and
its commander , Colonel William W. Momyer . Given little guidance from battle - experienced pilots , the 99th 's first combat mission was to attack the small
strategic volcanic island of Pantelleria in the Mediterranean Sea to clear the sea lanes for the Allied invasion of Sicily in July 1943 . The air assault on the
island began 30 May 1943 . The 99th flew its first combat mission on 2 June .
</item 11>

<item 12>
Tuskegee Airmen
Later that year , the Air Corps replaced Kimble . His replacement had been the director of instruction at Tuskegee Army Airfield , Major Noel F. Parrish .
Counter to the prevalent racism of the day , Parrish was fair and open - minded and petitioned Washington to allow the Tuskegee Airmen to serve in combat .
Instrument certificate for Tuskegee Airman Robert M. Glass , signed by Parrish The strict racial segregation the U.S. Army required gave way in the face of the
requirements for complex training in technical vocations . Typical of the process was the development of separate African - American flight surgeons to support
the operations and training of the Tuskegee Airmen . Before the development of this unit , no U.S. Army flight surgeons had been black . Training of African -
American men as aviation medical examiners was conducted through correspondence courses until 1943 , when two black physicians were admitted to the U.S. Army
School of Aviation Medicine at Randolph Field , Texas . This was one of the earliest racially integrated courses in the U.S. Army .
</item 12>

<item 13>
Tuskegee Airmen
Some ground crews trained at Mather before rotating to Inglewood . Gunners learned to shoot at Eglin Field , Florida . Bombers - navigators learned their trades
at Hondo Army Air Field and Midland Air Field , Texas or at Roswell , New Mexico . Training of the new African - American crewmen also took place at Sioux Falls
, South Dakota , Lincoln , Nebraska , and Scott Field , Belleville , Illinois . Once trained , the air and ground crews would be spliced into a working unit at
Selfridge . Command difficulties ( edit ) The new group 's first commanding officer was Colonel Robert Selway , who had also commanded the 332nd Fighter Group
before it deployed for combat overseas . Like his ranking officer , Major General Frank O'Driscoll Hunter from Georgia , Selway was a racial segregationist .
Hunter was blunt about it , saying such things as , `` ... racial friction will occur if colored and white pilots are trained together . '' He backed Selway 's
violations of Army Regulation 210 - 10 , which forbade segregation of air base facilities .
</item 13>

<item 14>
Tuskegee Airmen
Psychologists employed in these research studies and training programs used some of the first standardized tests to quantify IQ , dexterity and leadership
qualities to select and train the best - suited personnel for the roles of bombardier , navigator , and pilot . The Air Corps determined that the existing
programs would be used for all units , including all - black units . At Tuskegee , this effort continued with the selection and training of the Tuskegee Airmen
. The War Department set up a system to accept only those with a level of flight experience or higher education which ensured that only the most able and
intelligent African - American applicants were able to join . The first Lady 's flight ( edit ) The budding flight program at Tuskegee received a publicity
boost when First Lady Eleanor Roosevelt inspected it in March 1941 , and flew with African - American chief civilian instructor C. Alfred `` Chief '' Anderson .
Anderson , who had been flying since 1929 , and was responsible for training thousands of rookie pilots , took his prestigious passenger on a half - hour flight
in a Piper J - 3 Cub . After landing , she cheerfully announced , `` Well , you can fly all right . ''
</item 14>

<item 15>
Tuskegee Airmen
This particular P - 51C is part of the Red Tail Project The Stearman Kaydet training aircraft used by the Tuskegee Airmen , bearing the name Spirit of Tuskegee
Portrait of Tuskegee airman Edward M. Thomas by photographer Toni Frissell , March 1945 Before the Tuskegee Airmen , no African - American had been a U.S.
military pilot . In 1917 , African - American men had tried to become aerial observers , but were rejected . African - American Eugene Bullard served in the
French air service during World War I , because he was not allowed to serve in an American unit . Instead , Bullard returned to infantry duty with the French .
The racially motivated rejections of World War I African - American recruits sparked more than two decades of advocacy by African - Americans who wished to
enlist and train as military aviators . The effort was led by such prominent civil rights leaders as Walter White of the National Association for the
Advancement of Colored People , labor union leader A. Philip Randolph , and Judge William H. Hastie .
</item 15>

<item 16>
Tuskegee Airmen
This small number of enlisted men became the core of other black squadrons forming at Tuskegee and Maxwell Fields in Alabama . The Tuskegee program officially
began June 1941 with the 99th Pursuit Squadron at Tuskegee University . The unit consisted of 47 officers and 429 enlisted men , and was backed by an entire
service arm . After primary training at Moton Field , they were moved to the nearby Tuskegee Army Air Field , about 10 miles ( 16 km ) to the west for
conversion training onto operational types . Consequently , Tuskegee Army Air Field became the only Army installation performing three phases of pilot training
( basic , advanced , and transition ) at a single location . Initial planning called for 500 personnel in residence at a time . By mid-1942 , over six times
that many were stationed at Tuskegee , even though only two squadrons were training there . War poster featuring a Tuskegee Airman Tuskegee Army Airfield was
similar to already - existing airfields reserved for training white pilots , such as Maxwell Field , only 40 miles ( 64 km ) distant .
</item 16>

<item 17>
Tuskegee Airmen
After landing , she cheerfully announced , `` Well , you can fly all right . '' The subsequent brouhaha over the First Lady 's flight had such an impact it is
often mistakenly cited as the start of the CPTP at Tuskegee , even though the program was already five months old . Eleanor Roosevelt used her position as a
trustee of the Julius Rosenwald Fund to arrange a loan of $175,000 to help finance the building of Moton Field . Formation ( edit ) Major James A. Ellison
returns the salute of Mac Ross , as he reviews the first class of Tuskegee cadets ; flight line at U.S. Army Air Corps basic and advanced flying school , with
Vultee BT - 13 trainers in the background , Tuskegee , Alabama , 1941 On 11 September 1941 , the 99th Pursuit Squadron was activated at Chanute Field in Rantoul
, Illinois . A cadre of 271 enlisted men was trained in aircraft ground support trades at Chanute , beginning in July 1941 ; the skills being taught were so
technical that setting up segregated classes was deemed impossible .
</item 17>

<item 18>
Tuskegee Airmen
) . Another one of the Airmen ( Craig Robinson ) says to Amelia Earhart ( Amy Adams ) , `` A lot of people did n't think we could fly , either ... thanks for
clearing the runway for us . '' Black Angels Over Tuskegee ( 2015 ) , an Off - Broadway play about the Airmen written and directed by Layon Gray , currently
performs in New York City . Squadron images ( edit ) Patch of the 99th Fighter Squadron Patch of the 100th Fighter Squadron Patch of the 301st Fighter Squadron
Patch of the 302d Fighter Squadron See also ( edit ) United States Air Force portal 92nd Infantry Division 93rd Infantry Division 555th Parachute Infantry
Battalion `` Triple Nicklel '' 761st Tank Battalion Bessie Coleman -- first African - American civil aviator Fly ( 2009 play about the Tuskegee Airmen ) List of
African - American Medal of Honor recipients Military history of African - Americans Racial discrimination against African - Americans in the U.S.
</item 18>

<item 19>
Tuskegee Airmen
Finally , on 3 April 1939 , Appropriations Bill Public Law 18 was passed by Congress containing an amendment by Senator Harry H. Schwartz , designating funds
for training African - American pilots . The War Department managed to put the money into funds of civilian flight schools willing to train black Americans .
War Department tradition and policy mandated the segregation of African - Americans into separate military units staffed by white officers , as had been done
previously with the 9th Cavalry , 10th Cavalry , 24th Infantry Regiment and 25th Infantry Regiment . When the appropriation of funds for aviation training
created opportunities for pilot cadets , their numbers diminished the rosters of these older units . In 1941 , the War Department and the Army Air Corps , under
pressure -- three months before its transformation into the USAAF -- constituted the first all - black flying unit , the 99th Pursuit Squadron . Due to the
restrictive nature of selection policies , the situation did not seem promising for African - Americans since , in 1940 , the U.S. Census Bureau reported there
were only 124 African - American pilots in the nation .
</item 19>

<item 20>
Tuskegee Airmen
Milton Crenchaw Clarence Dart Alfonza W. Davis Gene Derricotte Charles Dryden Julius Freeman Joseph Gomer Oliver Goodall Arthur C. Harmon Raymond V. Haysbert
Percy Heath Mitchell Higginbotham Daniel `` Chappie '' James Jr . Alexander Jefferson Herman A. Johnson James B. Knighten Charles William Ledbetter Hiram Mann
Charles McGee John Mosley Fitzroy Newsum Wendell O. Pruitt Louis R. Purnell Sr . Lawrence E. Roberts Isaiah Edward Robinson Jr . Robert Searcy David Showell
Wilmeth Sidat - Singh Eugene Smith Vernon Sport Lowell Steward Charles `` Chuck '' Stone Jr . Percy Sutton Roger Terry Robert B. Tresville Spann Watson Malvin
`` Mal '' Whitfield Henry Wise Jr .
</item 20>
=== END ITEM id=2f8895c793235b17 ===
