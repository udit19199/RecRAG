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

=== ITEM id=31886f91ce65ea95 ===
Gold sentences and facts:
Sentence 0: No . overall No. in season Title Directed by Written by Original release date `` Chapter One : The Vanishing of Will Byers '' The Duffer Brothers The Duffer Brothers July 15 , 2016 ( 2016 - 07 - 15 ) On November 6 , 1983 , in a U.S. Department of Energy laboratory in the town of Hawkins , Indiana , a scientist is attacked by an unseen creature . While bicycling home from a Dungeons & Dragons session with his friends , 12 - year - old Will Byers encounters the creature and vanishes . The next day , a buzz - cut young girl wearing a hospital gown steals food from a local diner . The owner , Benny , takes pity on her and feeds her before calling social services . From a tattoo on her arm , he learns that her name is Eleven . A woman posing as a social worker arrives and murders Benny . Armed men search the diner for Eleven , but she escapes . Will 's mother Joyce believes she hears Will 's voice on a distorted phone call , but her phone short circuits . Will 's friends Mike , Dustin , and Lucas search for Will in the woods and find Eleven . `` Chapter Two : The Weirdo on Maple Street '' The Duffer Brothers The Duffer Brothers July 15 , 2016 ( 2016 - 07 - 15 ) The boys bring Eleven to Mike 's house , where she sleeps in the basement . The next day , Mike nicknames her `` El '' . She says that `` bad people '' are looking for her and refuses to meet Mike 's parents . Scientists from the laboratory find a substance oozing from the walls of Joyce 's home . At Mike 's home , Eleven recognizes and points out Will in a photo . Dustin and Lucas want to inform Mike 's parents about Eleven , but she uses psychokinesis to stop them . While searching for Will , Mr. Clarke , the boys ' science teacher , discovers a scrap of a hospital gown outside the laboratory grounds . Nancy goes with her friend Barb to a party at her boyfriend Steve 's house . Will 's brother Jonathan investigates the woods where Will went missing . Hearing screaming , he runs to help but finds only Steve , Nancy , and their friends roughhousing around Steve 's swimming pool . He secretly photographs them . Barb , left alone by the poolside , vanishes . Joyce receives another call from Will , hears music from his room , and sees something coming through the wall . `` Chapter Three : Holly , Jolly '' Shawn Levy Jessica Mecklenburg July 15 , 2016 ( 2016 - 07 - 15 ) Barb wakes up in an empty and decaying pool . She screams for Nancy and attempts to climb out but is dragged down by something unseen . Joyce strings Christmas lights around her home to talk to Will , who can turn them on and off . Hawkins Lab director Dr. Martin Brenner allows Hopper to view the lab 's security camera footage . Hopper realizes it is fake . He and his deputies research Hawkins Lab , Brenner , and a woman named Terry Ives who claimed her daughter was taken by Brenner . Eleven has a flashback in which Brenner , whom she calls `` Papa , '' has her put in solitary confinement for refusing to telekinetically harm a cat . Nancy worries about Barb , who is missing . Steve and his friends discover Jonathan 's photographs . They destroy them and his camera . Nancy recovers a photo of Barb by the poolside and returns to Steve 's house to search for her . Nancy finds Barb 's car and sees the creature in the woods . Joyce establishes a code with Will using the lights , which he uses to tell her that he is alive but unsafe . He tells Joyce to run as a creature begins to climb through her wall . Will 's apparent body is discovered in the water at a quarry . `` Chapter Four : The Body '' Shawn Levy Justin Doble July 15 , 2016 ( 2016 - 07 - 15 ) Eleven proves to the boys that Will is still alive by making contact through Mike 's walkie - talkie . Joyce goes to the morgue to view the body and refuses to believe it is Will . The boys give Eleven a makeover so they can sneak her into school . Joyce hears Will in her living room wall . Tearing away the wallpaper , she sees him behind a membrane . At school , Eleven uses Mr. Clarke 's ham radio to channel Will talking to his mother . Joyce demolishes the wall with an axe but reveals only her front porch . Nancy discovers a figure behind Barb in Jonathan 's photo . Jonathan realizes that the figure matches his mother 's description of the creature : a humanoid figure with long arms and no face . Nancy tells the police about her missing friend and subsequently admits to her mother that she slept with Steve . When she tells Steve about the police , she is irritated that he cares only about not getting in trouble with his father . Hopper confronts the state trooper who found Will 's body and beats him until he admits he was ordered to lie . Hopper goes to the morgue and finds that Will 's supposed body is a dummy . He breaks into Hawkins laboratory . 5 5 `` Chapter Five : The Flea and the Acrobat '' The Duffer Brothers Alison Tatlock July 15 , 2016 ( 2016 - 07 - 15 ) Will 's father Lonnie assures Joyce her experiences are hallucinations . Hopper discovers a portal in the basement of the lab but is knocked out by the lab 's guards . He wakes at home and discovers a hidden microphone . Sheriff 's deputies inform Hopper that Barb 's car was found , but Hopper finds the state 's involvement suspicious . The boys determine Will is trapped in an alternate dimension Eleven calls the `` Upside Down , '' and he is being pursued by a monster similar to a Demogorgon . After Will 's funeral , science teacher Mr. Clarke tells the boys that a high - energy spacetime tear could create a passage between dimensions . Using their compasses , they search for a disruption in the Earth 's electromagnetic field . Eleven remembers encountering the creature during a lab experiment , and afraid , she redirects the compasses . Lucas notices and confronts her . Mike defends her , he and Lucas fight , and Eleven telekinetically flings Lucas off Mike . While Dustin and Mike tend to the unconscious Lucas , Eleven disappears . In the woods , Nancy and Jonathan find a wounded deer . The creature drags the deer away , and Nancy follows the trail of blood to a portal to the Upside Down . She crawls through and discovers the creature feasting upon the deer . She snaps a twig and draws the creature 's attention . 6 6 `` Chapter Six : The Monster '' The Duffer Brothers Jessie Nickson - Lopez July 15 , 2016 ( 2016 - 07 - 15 ) Jonathan pulls Nancy back through the portal and saves her from the monster . Later , Steve sees them together through her bedroom window and assumes they are dating . Nancy and Jonathan resolve to kill the monster and purchase supplies from an army surplus store . During a fist fight with Steve , Jonathan inadvertently assaults a police officer and is arrested . Joyce and Hopper track down Terry Ives , who is catatonic and tended by her sister Becky . Becky explains that Terry underwent Project MKUltra testing while unknowingly pregnant ; she believed her daughter Jane was kidnapped by Brenner at birth . Joyce and Hopper conclude Eleven is likely Jane . Eleven shoplifts Eggo waffles . She recalls being asked to contact the monster and accidentally opening the portal to the Upside Down in the laboratory basement . While searching for Eleven , Mike and Dustin are ambushed by school bullies Troy and James . Troy holds Dustin at knifepoint and demands Mike make a suicidal jump into the lake where Will 's body was discovered . Mike jumps but is levitated to safety by Eleven , who scares away the bullies . Lucas realizes agents from the laboratory are heading to Mike 's house . 7 7 `` Chapter Seven : The Bathtub '' The Duffer Brothers Justin Doble July 15 , 2016 ( 2016 - 07 - 15 ) Lucas warns Mike via walkie - talkie that government agents are en route . Mike , Dustin , and Eleven flee . Eleven telekinetically flips a van that blocks their path , and the kids escape . Lucas reconciles with Mike and Eleven . Joyce and Hopper are called to the police station because of Jonathan 's assault . Jonathan and Nancy reveal their knowledge of the monster to Joyce and Hopper . The group contacts Mike and his friends and they rendezvous . They ask Eleven to search for Will and Barb , but her earlier feats have left her too weak to find them . To amplify Eleven 's powers , they break into the middle school and build a sensory - deprivation tank . Eleven finds Barb 's corpse with a slug - like creature crawling out of her mouth . With Joyce 's help , she finds Will alive , hiding in the Upside Down `` Castle Byers , '' his backyard fort . Hopper and Joyce break into Hawkins Laboratory but are apprehended by security guards . Nancy and Jonathan resolve to kill the monster and steal their hunting gear back from the police station . In the Upside Down , the monster breaks into the fort where Will is hiding . 8 8 `` Chapter Eight : The Upside Down '' The Duffer Brothers Story by : Paul Dichter Teleplay by : The Duffer Brothers July 15 , 2016 ( 2016 - 07 - 15 ) Hopper gives up Eleven 's location so that he and Joyce can enter the Upside Down . They find Will unconscious in the Upside - Down town library . They pull a tendril out of his throat , perform CPR , and revive him . Nancy and Jonathan booby - trap the Byers ' home , then cut their hands to attract the monster with their blood . Steve arrives , intending to apologize to Jonathan about their fight , but the monster attacks . The monster springs the trap but escapes back to the Upside Down . Eleven and the boys hide in the middle school . Mike asks Eleven to a school dance , the Snow Ball , and kisses her . The military storms the school to re-capture Eleven , but she kills them and collapses . As Brenner cradles her , the monster attacks , apparently killing him . The boys hide Eleven in a classroom . The monster corners them , but Eleven pins it against a wall . She says goodbye to Mike , disintegrates the monster , and vanishes . Will is hospitalized and reunited with his mother , brother , and friends . Hopper is reluctantly picked up by a black car . One month later , Nancy and Steve are back together , and both are friends with Jonathan . Hopper leaves Eggo waffles and other food in a box in the woods . Will coughs up a slug - like creature and has a vision of the world as the Upside Down , but he hides this from his family .
  Fact 0.0: The table lists, for each episode, its overall number, its number in the season, its title, its director, its writers, and its original release date.
  Fact 0.1: Chapter One: The Vanishing of Will Byers was directed by The Duffer Brothers and written by The Duffer Brothers.
  Fact 0.2: Chapter One: The Vanishing of Will Byers was released on July 15, 2016.
  Fact 0.3: On November 6, 1983, in a U.S. Department of Energy laboratory in the town of Hawkins, Indiana, a scientist is attacked by an unseen creature.
  Fact 0.4: While bicycling home from a Dungeons & Dragons session with his friends, 12-year-old Will Byers encounters the creature and vanishes.
  Fact 0.5: The next day, a buzz-cut young girl wearing a hospital gown steals food from a local diner.
  Fact 0.6: The diner's owner, Benny, takes pity on the girl and feeds her before calling social services.
  Fact 0.7: From a tattoo on her arm, Benny learns that the girl's name is Eleven.
  Fact 0.8: A woman posing as a social worker arrives and murders Benny.
  Fact 0.9: Armed men search the diner for Eleven, but she escapes.
  Fact 0.10: Will's mother Joyce believes she hears Will's voice on a distorted phone call, but her phone short circuits.
  Fact 0.11: Will's friends Mike, Dustin, and Lucas search for Will in the woods and find Eleven.
  Fact 0.12: Chapter Two: The Weirdo on Maple Street was directed by The Duffer Brothers and written by The Duffer Brothers.
  Fact 0.13: Chapter Two: The Weirdo on Maple Street was released on July 15, 2016.
  Fact 0.14: The boys bring Eleven to Mike's house, where she sleeps in the basement.
  Fact 0.15: The next day, Mike nicknames her "El".
  Fact 0.16: Eleven says that "bad people" are looking for her and refuses to meet Mike's parents.
  Fact 0.17: Scientists from the laboratory find a substance oozing from the walls of Joyce's home.
  Fact 0.18: At Mike's home, Eleven recognizes and points out Will in a photo.
  Fact 0.19: Dustin and Lucas want to inform Mike's parents about Eleven, but she uses psychokinesis to stop them.
  Fact 0.20: While searching for Will, Mr. Clarke, the boys' science teacher, discovers a scrap of a hospital gown outside the laboratory grounds.
  Fact 0.21: Nancy goes with her friend Barb to a party at her boyfriend Steve's house.
  Fact 0.22: Will's brother Jonathan investigates the woods where Will went missing.
  Fact 0.23: Hearing screaming, Jonathan runs to help but finds only Steve, Nancy, and their friends roughhousing around Steve's swimming pool.
  Fact 0.24: Jonathan secretly photographs Steve, Nancy, and their friends.
  Fact 0.25: Barb, left alone by the poolside, vanishes.
  Fact 0.26: Joyce receives another call from Will, hears music from his room, and sees something coming through the wall.
  Fact 0.27: Chapter Three: Holly, Jolly was directed by Shawn Levy and written by Jessica Mecklenburg.
  Fact 0.28: Chapter Three: Holly, Jolly was released on July 15, 2016.
  Fact 0.29: Barb wakes up in an empty and decaying pool.
  Fact 0.30: Barb screams for Nancy and attempts to climb out but is dragged down by something unseen.
  Fact 0.31: Joyce strings Christmas lights around her home to talk to Will, who can turn them on and off.
  Fact 0.32: Hawkins Lab director Dr. Martin Brenner allows Hopper to view the lab's security camera footage.
  Fact 0.33: Hopper realizes the footage is fake.
  Fact 0.34: Hopper and his deputies research Hawkins Lab, Brenner, and a woman named Terry Ives, who claimed her daughter was taken by Brenner.
  Fact 0.35: Eleven has a flashback in which Brenner, whom she calls "Papa," has her put in solitary confinement for refusing to telekinetically harm a cat.
  Fact 0.36: Nancy worries about Barb, who is missing.
  Fact 0.37: Steve and his friends discover Jonathan's photographs.
  Fact 0.38: Steve and his friends destroy Jonathan's photographs and his camera.
  Fact 0.39: Nancy recovers a photo of Barb by the poolside and returns to Steve's house to search for her.
  Fact 0.40: Nancy finds Barb's car and sees the creature in the woods.
  Fact 0.41: Joyce establishes a code with Will using the lights, which he uses to tell her that he is alive but unsafe.
  Fact 0.42: Will tells Joyce to run as a creature begins to climb through her wall.
  Fact 0.43: Will's apparent body is discovered in the water at a quarry.
  Fact 0.44: Chapter Four: The Body was directed by Shawn Levy and written by Justin Doble.
  Fact 0.45: Chapter Four: The Body was released on July 15, 2016.
  Fact 0.46: Eleven proves to the boys that Will is still alive by making contact through Mike's walkie-talkie.
  Fact 0.47: Joyce goes to the morgue to view the body and refuses to believe it is Will.
  Fact 0.48: The boys give Eleven a makeover so they can sneak her into school.
  Fact 0.49: Joyce hears Will in her living room wall.
  Fact 0.50: Tearing away the wallpaper, Joyce sees Will behind a membrane.
  Fact 0.51: At school, Eleven uses Mr. Clarke's ham radio to channel Will talking to his mother.
  Fact 0.52: Joyce demolishes the wall with an axe but reveals only her front porch.
  Fact 0.53: Nancy discovers a figure behind Barb in Jonathan's photo.
  Fact 0.54: Jonathan realizes the figure matches his mother's description of the creature: a humanoid figure with long arms and no face.
  Fact 0.55: Nancy tells the police about her missing friend.
  Fact 0.56: Nancy subsequently admits to her mother that she slept with Steve.
  Fact 0.57: When Nancy tells Steve about the police, she is irritated that he cares only about not getting in trouble with his father.
  Fact 0.58: Hopper confronts the state trooper who found Will's body and beats him until he admits he was ordered to lie.
  Fact 0.59: Hopper goes to the morgue and finds that Will's supposed body is a dummy.
  Fact 0.60: Hopper breaks into Hawkins laboratory.
  Fact 0.61: Chapter Five: The Flea and the Acrobat was directed by The Duffer Brothers and written by Alison Tatlock.
  Fact 0.62: Chapter Five: The Flea and the Acrobat was released on July 15, 2016.
  Fact 0.63: Will's father Lonnie assures Joyce her experiences are hallucinations.
  Fact 0.64: Hopper discovers a portal in the basement of the lab but is knocked out by the lab's guards.
  Fact 0.65: Hopper wakes at home and discovers a hidden microphone.
  Fact 0.66: Sheriff's deputies inform Hopper that Barb's car was found.
  Fact 0.67: Hopper finds the state's involvement suspicious.
  Fact 0.68: The boys determine Will is trapped in an alternate dimension that Eleven calls the "Upside Down."
  Fact 0.69: The boys determine Will is being pursued by a monster similar to a Demogorgon.
  Fact 0.70: After Will's funeral, science teacher Mr. Clarke tells the boys that a high-energy spacetime tear could create a passage between dimensions.
  Fact 0.71: Using their compasses, the boys search for a disruption in the Earth's electromagnetic field.
  Fact 0.72: Eleven remembers encountering the creature during a lab experiment.
  Fact 0.73: Afraid, Eleven redirects the compasses.
  Fact 0.74: Lucas notices and confronts Eleven.
  Fact 0.75: Mike defends Eleven, and he and Lucas fight.
  Fact 0.76: Eleven telekinetically flings Lucas off Mike.
  Fact 0.77: While Dustin and Mike tend to the unconscious Lucas, Eleven disappears.
  Fact 0.78: In the woods, Nancy and Jonathan find a wounded deer.
  Fact 0.79: The creature drags the deer away, and Nancy follows the trail of blood to a portal to the Upside Down.
  Fact 0.80: Nancy crawls through the portal and discovers the creature feasting upon the deer.
  Fact 0.81: Nancy snaps a twig and draws the creature's attention.
  Fact 0.82: Chapter Six: The Monster was directed by The Duffer Brothers and written by Jessie Nickson-Lopez.
  Fact 0.83: Chapter Six: The Monster was released on July 15, 2016.
  Fact 0.84: Jonathan pulls Nancy back through the portal and saves her from the monster.
  Fact 0.85: Later, Steve sees Nancy and Jonathan together through her bedroom window and assumes they are dating.
  Fact 0.86: Nancy and Jonathan resolve to kill the monster and purchase supplies from an army surplus store.
  Fact 0.87: During a fist fight with Steve, Jonathan inadvertently assaults a police officer and is arrested.
  Fact 0.88: Joyce and Hopper track down Terry Ives, who is catatonic and tended by her sister Becky.
  Fact 0.89: Becky explains that Terry underwent Project MKUltra testing while unknowingly pregnant.
  Fact 0.90: Becky explains that Terry believed her daughter Jane was kidnapped by Brenner at birth.
  Fact 0.91: Joyce and Hopper conclude Eleven is likely Jane.
  Fact 0.92: Eleven shoplifts Eggo waffles.
  Fact 0.93: Eleven recalls being asked to contact the monster and accidentally opening the portal to the Upside Down in the laboratory basement.
  Fact 0.94: While searching for Eleven, Mike and Dustin are ambushed by school bullies Troy and James.
  Fact 0.95: Troy holds Dustin at knifepoint and demands Mike make a suicidal jump into the lake where Will's body was discovered.
  Fact 0.96: Mike jumps but is levitated to safety by Eleven, who scares away the bullies.
  Fact 0.97: Lucas realizes agents from the laboratory are heading to Mike's house.
  Fact 0.98: Chapter Seven: The Bathtub was directed by The Duffer Brothers and written by Justin Doble.
  Fact 0.99: Chapter Seven: The Bathtub was released on July 15, 2016.
  Fact 0.100: Lucas warns Mike via walkie-talkie that government agents are en route.
  Fact 0.101: Mike, Dustin, and Eleven flee.
  Fact 0.102: Eleven telekinetically flips a van that blocks their path, and the kids escape.
  Fact 0.103: Lucas reconciles with Mike and Eleven.
  Fact 0.104: Joyce and Hopper are called to the police station because of Jonathan's assault.
  Fact 0.105: Jonathan and Nancy reveal their knowledge of the monster to Joyce and Hopper.
  Fact 0.106: The group contacts Mike and his friends, and they rendezvous.
  Fact 0.107: The group asks Eleven to search for Will and Barb, but her earlier feats have left her too weak to find them.
  Fact 0.108: To amplify Eleven's powers, the group breaks into the middle school and builds a sensory-deprivation tank.
  Fact 0.109: Eleven finds Barb's corpse with a slug-like creature crawling out of her mouth.
  Fact 0.110: With Joyce's help, Eleven finds Will alive, hiding in the Upside Down "Castle Byers," his backyard fort.
  Fact 0.111: Hopper and Joyce break into Hawkins Laboratory but are apprehended by security guards.
  Fact 0.112: Nancy and Jonathan resolve to kill the monster and steal their hunting gear back from the police station.
  Fact 0.113: In the Upside Down, the monster breaks into the fort where Will is hiding.
  Fact 0.114: Chapter Eight: The Upside Down was directed by The Duffer Brothers, with story by Paul Dichter and teleplay by The Duffer Brothers.
  Fact 0.115: Chapter Eight: The Upside Down was released on July 15, 2016.
  Fact 0.116: Hopper gives up Eleven's location so that he and Joyce can enter the Upside Down.
  Fact 0.117: Hopper and Joyce find Will unconscious in the Upside-Down town library.
  Fact 0.118: Hopper and Joyce pull a tendril out of Will's throat, perform CPR, and revive him.
  Fact 0.119: Nancy and Jonathan booby-trap the Byers' home, then cut their hands to attract the monster with their blood.
  Fact 0.120: Steve arrives, intending to apologize to Jonathan about their fight, but the monster attacks.
  Fact 0.121: The monster springs the trap but escapes back to the Upside Down.
  Fact 0.122: Eleven and the boys hide in the middle school.
  Fact 0.123: Mike asks Eleven to a school dance, the Snow Ball, and kisses her.
  Fact 0.124: The military storms the school to re-capture Eleven, but she kills them and collapses.
  Fact 0.125: As Brenner cradles Eleven, the monster attacks, apparently killing him.
  Fact 0.126: The boys hide Eleven in a classroom.
  Fact 0.127: The monster corners the boys and Eleven, but Eleven pins it against a wall.
  Fact 0.128: Eleven says goodbye to Mike, disintegrates the monster, and vanishes.
  Fact 0.129: Will is hospitalized and reunited with his mother, brother, and friends.
  Fact 0.130: Hopper is reluctantly picked up by a black car.
  Fact 0.131: One month later, Nancy and Steve are back together, and both are friends with Jonathan.
  Fact 0.132: Hopper leaves Eggo waffles and other food in a box in the woods.
  Fact 0.133: Will coughs up a slug-like creature and has a vision of the world as the Upside Down, but he hides this from his family.

Retrieved items:
<item 1>
Stranger Things
Gaten Matarazzo as Dustin Henderson , one of Will 's friends . His cleidocranial dysplasia causes him to lisp . In the second season , he is proud of his new
front teeth and is attracted to Max . Caleb McLaughlin as Lucas Sinclair , one of Will 's friends . He is wary of Eleven but later befriends her . In season two
, he is one of Max 's love interests . Natalia Dyer as Nancy Wheeler , daughter of Karen and Ted and older sister of Mike . In season one , she is Steve
Harrington 's girlfriend . In season two , she becomes Jonathan Byers ' girlfriend . Charlie Heaton as Jonathan Byers , the older brother of Will Byers and the
son of Joyce Byers . He is a quiet teenager , an outsider at school , and an aspiring photographer . He is close with his mother and brother , and he becomes
the boyfriend of Nancy Wheeler . Cara Buono as Karen Wheeler , mother of teenaged Nancy , middle schooler Mike , and toddler Holly . Matthew Modine as Martin
Brenner , the scientist in charge of Hawkins Laboratory .
</item 1>

<item 2>
Stranger Things
Additional casting followed two months later with Finn Wolfhard as Mike , Millie Bobby Brown in an undisclosed role , Gaten Matarazzo as Dustin , Caleb
McLaughlin as Lucas , Natalia Dyer as Nancy , and Charlie Heaton as Jonathan . In September 2015 , Cara Buono joined the cast as Karen , followed by Matthew
Modine as Martin Brenner a month later . Additional cast who recur for the first season include Noah Schnapp as Will , Shannon Purser as Barbara `` Barb ''
Holland , Joe Keery as Steve Harrington , and Ross Partridge as Lonnie , among others . Actors auditioning for the children roles read lines from Stand By Me .
The Duffer Brothers estimated they went through about a thousand different child actors for the roles . They noted that Wolfhard was already `` a movie buff ''
of the films from the 1980s period and easily filled the role , while they found Matarazzo 's audition to be much more authentic than most of the other audition
tapes , and selected him after a single viewing of his audition tape .
</item 2>

<item 3>
Stranger Things
Eleven has a flashback in which Brenner , whom she calls `` Papa , '' has her put in solitary confinement for refusing to telekinetically harm a cat . Nancy
worries about Barb , who is missing . Steve and his friends discover Jonathan 's photographs . They destroy them and his camera . Nancy recovers a photo of Barb
by the poolside and returns to Steve 's house to search for her . Nancy finds Barb 's car and sees the creature in the woods . Joyce establishes a code with
Will using the lights , which he uses to tell her that he is alive but unsafe . He tells Joyce to run as a creature begins to climb through her wall . Will 's
apparent body is discovered in the water at a quarry . `` Chapter Four : The Body '' Shawn Levy Justin Doble July 15 , 2016 ( 2016 - 07 - 15 ) Eleven proves to
the boys that Will is still alive by making contact through Mike 's walkie - talkie . Joyce goes to the morgue to view the body and refuses to believe it is
Will . The boys give Eleven a makeover so they can sneak her into school .
</item 3>

<item 4>
Stranger Things
Cast and characters The Duffer Brothers , Shawn Levy and the main cast of season 2 of Stranger Things at the 2017 San Diego Comic - Con International Main
Winona Ryder as Joyce Byers , the mother of Will and Jonathan Byers . She is divorced from Lonnie Byers . David Harbour as Jim Hopper , chief of Hawkins Police
Department . After his young daughter died of cancer , Hopper got divorced and lapsed into alcoholism . Finn Wolfhard as Mike Wheeler , son of Karen and Ted ,
younger brother of Nancy , and one of three friends of Will Byers . He is an intelligent and conscientious student and is committed to his friends . He develops
romantic feelings for Eleven . Millie Bobby Brown as Eleven ( `` El '' ) , a young girl with psychokinetic abilities and a limited vocabulary . Her real name is
Jane , the biological daughter of Terry Ives . After escaping from Hawkins Laboratory , where experiments were being performed on her , she befriends Mike ,
Dustin , and Lucas . She develops romantic feelings for Mike . Gaten Matarazzo as Dustin Henderson , one of Will 's friends .
</item 4>

<item 5>
Stranger Things
Jonathan and Nancy play Owens ' confession to Bauman . The three agree to publicize a watered down and more believable story about Barb dying from toxins
released by the lab . Dustin traps Dart in his root cellar and recruits Steve to fight it . Owens and the lab scientists realize the soil from the infected
pumpkin patches is part of a hive mind . Eleven hitchhikes to Terry 's house . She telepathically communicates with Terry , seeing images of another child kept
in Hawkins Lab and of Terry being crippled by forced shock therapy . Bob figures out Hopper 's location , and he and Joyce enter the tunnels to rescue him .
They are joined by scientists from Hawkins Lab . As the scientists burn the vines filling the tunnels , Will screams in agony and collapses . 14 6 `` Chapter
Six : The Spy '' Andrew Stanton Kate Trefry October 27 , 2017 ( 2017 - 10 - 27 ) Will is rushed to the lab , where he can not recognize Bob , Hopper , or Owens
. Owens speculates that damaging the tunnels may be lethal to Will .
</item 5>

<item 6>
Stranger Things
Gaten Matarazzo , Noah Schnapp , Randy Havens , and Bill Nye Sean Astin October 27 , 2017 ( 2017 - 10 - 27 ) 6 `` The New Class '' Sadie Sink , Brett Gelman ,
Dacre Montgomery , and Linnea Berthelsen Sean Astin and Paul Reiser October 27 , 2017 ( 2017 - 10 - 27 ) 7 `` Closing the Gate '' Shawn Levy , The Duffer
Brothers , Millie Bobby Brown , Noah Schnapp , and Natalia Dyer David Harbour , Sean Astin , and Eddie Tsang October 27 , 2017 ( 2017 - 10 - 27 ) Mobile video
game Netflix and BonusXP developed a free mobile game tie - in for Stranger Things , released to iOS and Android devices on October 4 , 2017 . The game uses a
retro - pixel style of art , similar to games for the Super Nintendo Entertainment System . The game is loosely based on the Stranger Things story after season
one , with the player starting as Chief of Police Jim Hopper looking for the missing boys .
</item 6>

<item 7>
Stranger Things
The first season was released on Netflix on July 15 , 2016 . It received critical acclaim for its characterization , pacing , atmosphere , acting , soundtrack ,
directing , writing , and homages to 1980s genre films . The series has received several industry nominations and awards , including winning the Screen Actors
Guild Award for Outstanding Performance by an Ensemble in a Drama Series in 2016 , and receiving eighteen nominations for the 69th Primetime Emmy Awards ,
including Outstanding Drama Series . On August 31 , 2016 , Netflix renewed the series for a second season of nine episodes , which was released on October 27 ,
2017 . In December 2017 , Netflix ordered a third season . The Duffer Brothers have said that Stranger Things is likely to end after its fourth or fifth season
. Contents ( hide ) 1 Premise 2 Cast and characters 2.1 Main 2.2 Recurring 2.2. 1 Introduced in season one 2.2. 2 Introduced in season two 2.3 Guest 2.3. 1
Introduced in season one 2.3.
</item 7>

<item 8>
Stranger Things
Episodes Season 1 ( 2016 ) No . overall No. in season Title Directed by Written by Original release date `` Chapter One : The Vanishing of Will Byers '' The
Duffer Brothers The Duffer Brothers July 15 , 2016 ( 2016 - 07 - 15 ) On November 6 , 1983 , in a U.S. Department of Energy laboratory in the town of Hawkins ,
Indiana , a scientist is attacked by an unseen creature . While bicycling home from a Dungeons & Dragons session with his friends , 12 - year - old Will Byers
encounters the creature and vanishes . The next day , a buzz - cut young girl wearing a hospital gown steals food from a local diner . The owner , Benny , takes
pity on her and feeds her before calling social services . From a tattoo on her arm , he learns that her name is Eleven . A woman posing as a social worker
arrives and murders Benny . Armed men search the diner for Eleven , but she escapes . Will 's mother Joyce believes she hears Will 's voice on a distorted phone
call , but her phone short circuits .
</item 8>

<item 9>
Stranger Things
of seasons No. of episodes 17 ( list of episodes ) Production Executive producer ( s ) Karl Gajdusek Cindy Holland Brian Wright Matt Thunell Shawn Levy Dan
Cohen The Duffer Brothers Iain Paterson Shannon Tsang Location ( s ) Jackson , Georgia Cinematography Tim Ives Tod Campbell Running time 42 -- 62 minutes
Production company ( s ) 21 Laps Entertainment Monkey Massacre Distributor Netflix Release Original network Netflix Picture format 4K ( Ultra HD ) High dynamic
range Audio format Dolby Digital 5.1 Original release July 15 , 2016 ( 2016 - 07 - 15 ) -- present External links Website Stranger Things is an American science
fiction - horror web television series created , written , directed and co-executive produced by The Duffer Brothers , as well as co-executive produced by Shawn
Levy and Dan Cohen . The first season , released in July 2016 , stars Winona Ryder , David Harbour , Finn Wolfhard , Millie Bobby Brown , Gaten Matarazzo ,
Caleb McLaughlin , Natalia Dyer , Charlie Heaton , Cara Buono and Matthew Modine , with Noah Schnapp and Joe Keery in recurring roles .
</item 9>

<item 10>
Stranger Things
1 Introduced in season one 2.3. 2 Introduced in season two 3 Episodes 3.1 Season 1 ( 2016 ) 3.2 Season 2 ( 2017 ) 3.3 Season 3 4 Production 4.1 Development 4.2
Writing 4.3 Casting 4.4 Filming 4.5 Visual effects 4.6 Music 4.6. 1 Soundtracks 5 Release 5.1 Home media 6 Reception 6.1 Audience viewership 6.2 Critical
reception 6.2. 1 Season 1 6.2. 2 Season 2 6.3 Commentary 6.4 Awards and nominations 7 Other media 7.1 Beyond Stranger Things 7.2 Mobile video game 7.3
PlayStation VR game 7.4 Others 8 References 9 External links Premise Stranger Things is set in the fictional rural town of Hawkins , Indiana , during the early
1980s . The nearby Hawkins National Laboratory ostensibly performs scientific research for the United States Department of Energy , but secretly does
experiments into the paranormal and supernatural , including those that involve human test subjects .
</item 10>

<item 11>
Stranger Things
Joe Davison as a technician at Hawkins Laboratory . Priah Ferguson as Erica Sinclair , Lucas ' younger sister . Guest Introduced in season one Ross Partridge as
Lonnie Byers , the drunk , egotistical , selfish ex-husband of Joyce Byers and father of Jonathan and Will . He has a much younger girlfriend named Cynthia .
Chris Sullivan as Benny Hammond , owner and chef of Benny 's Burgers , and friend of Hopper . Andrew Benator as a scientist at Hawkins Laboratory . Glennellen
Anderson as Nicole , a classmate of Nancy , Steve and Jonathan . Pete Burris as the head of security at Hawkins Laboratory . Jerri Tubbs as Diane Hopper , Jim
's ex-wife . Amy Seimetz as Becky Ives , Terry 's sister who takes care of her . Elle Graham as Sarah Hopper , Jim and Diane 's daughter . Executive producer
Shawn Levy cameos as a morgue worker . Introduced in season two Kai L. Greene as Funshine , a member of Kali 's crew . James Landry Hébert as Axel , a member of
Kali 's crew .
</item 11>

<item 12>
Stranger Things
For the second season , Schnapp and Keery were promoted to series regulars , along with the additions of Sadie Sink , Dacre Montgomery , Sean Astin and Paul
Reiser . Set in the fictional town of Hawkins , Indiana , in the 1980s , the first season focuses on the investigation into the disappearance of a young boy
amid supernatural events occurring around the town including the appearance of a girl with psychokinetic abilities who helps the missing boy 's friends in their
own search . The second season , titled Stranger Things 2 , is set a year after the first , and deals with attempts of the characters to return to normal and
consequences that linger from the first season . The Duffer Brothers developed the series as a mix of investigative drama alongside supernatural elements with
childlike sensibilities , establishing its time frame in the 1980s and creating a homage to pop culture of that decade . Several themes and directorial aspects
were inspired and aesthetically informed by the works of Steven Spielberg , John Carpenter , and Stephen King , among others , including several films , anime
and video games . The first season was released on Netflix on July 15 , 2016 .
</item 12>

<item 13>
Stranger Things
Matthew Modine as Martin Brenner , the scientist in charge of Hawkins Laboratory . He is manipulative and remote . He and his team are searching for Eleven . He
reappears in season 2 briefly . Noah Schnapp as Will Byers , the younger brother of Jonathan Byers and the son of Joyce Byers . He is captured by a monster from
the `` Upside Down '' , an alternate dimension discovered by Hawkins Laboratory scientists . Schnapp was promoted to series regular for the second season ,
after recurring in the first . Sadie Sink as Maxine `` Max '' Mayfield / `` Madmax '' , Billy 's younger stepsister , and a tomboy who catches the attention of
both Lucas and Dustin . Joe Keery as Steve Harrington , a popular high school student and the boyfriend of Nancy Wheeler . He ostracizes Jonathan Byers , but
later comes to befriend him . He begins as Nancy 's boyfriend but breaks up with her in season two . Keery was promoted to series regular for the second season
, after recurring in the first . Dacre Montgomery as Billy Hargrove , Max 's violent and unpredictable older stepbrother .
</item 13>

<item 14>
Stranger Things
Birth. Movies. Death . Retrieved October 12 , 2017 . Jump up ^ Squires , John ( October 12 , 2017 ) . `` '' Stranger Things '' Season 1 Getting VHS - Style Blu
- ray Release at Target `` . Bloody Disgusting . Retrieved October 12 , 2017 . Jump up ^ Holloway , Daniel ( August 25 , 2016 ) . `` ' Stranger Things ' Ratings
: Where Series Ranks Among Netflix 's Most Watched '' . Variety . Retrieved August 26 , 2016 . Jump up ^ Butler , Bethoine ( September 23 , 2016 ) . `` '
Stranger Things ' won over most viewers in just two episodes , according to Netflix '' . Washington Post . Retrieved February 6 , 2017 . Jump up ^ Spangler ,
Todd ( August 18 , 2017 ) . `` Netflix 's ' Marvel 's The Defenders ' Poised for Binge - Viewing Pop , Data Indicates '' . Variety . Archived from the original
on August 20 , 2017 .
</item 14>

<item 15>
Stranger Things
He breaks into Hawkins laboratory . 5 5 `` Chapter Five : The Flea and the Acrobat '' The Duffer Brothers Alison Tatlock July 15 , 2016 ( 2016 - 07 - 15 ) Will
's father Lonnie assures Joyce her experiences are hallucinations . Hopper discovers a portal in the basement of the lab but is knocked out by the lab 's guards
. He wakes at home and discovers a hidden microphone . Sheriff 's deputies inform Hopper that Barb 's car was found , but Hopper finds the state 's involvement
suspicious . The boys determine Will is trapped in an alternate dimension Eleven calls the `` Upside Down , '' and he is being pursued by a monster similar to a
Demogorgon . After Will 's funeral , science teacher Mr. Clarke tells the boys that a high - energy spacetime tear could create a passage between dimensions .
Using their compasses , they search for a disruption in the Earth 's electromagnetic field . Eleven remembers encountering the creature during a lab experiment
, and afraid , she redirects the compasses . Lucas notices and confronts her .
</item 15>

<item 16>
Stranger Things
The boys give Eleven a makeover so they can sneak her into school . Joyce hears Will in her living room wall . Tearing away the wallpaper , she sees him behind
a membrane . At school , Eleven uses Mr. Clarke 's ham radio to channel Will talking to his mother . Joyce demolishes the wall with an axe but reveals only her
front porch . Nancy discovers a figure behind Barb in Jonathan 's photo . Jonathan realizes that the figure matches his mother 's description of the creature :
a humanoid figure with long arms and no face . Nancy tells the police about her missing friend and subsequently admits to her mother that she slept with Steve .
When she tells Steve about the police , she is irritated that he cares only about not getting in trouble with his father . Hopper confronts the state trooper
who found Will 's body and beats him until he admits he was ordered to lie . Hopper goes to the morgue and finds that Will 's supposed body is a dummy . He
breaks into Hawkins laboratory .
</item 16>

<item 17>
Stranger Things
Stranger Things - wikipedia Stranger Things Jump to : navigation , search For other uses , see Stranger Things ( disambiguation ) . Stranger Things Genre
Science fiction Horror Supernatural Period drama Created by The Duffer Brothers Starring Winona Ryder David Harbour Finn Wolfhard Millie Bobby Brown Gaten
Matarazzo Caleb McLaughlin Natalia Dyer Charlie Heaton Cara Buono Matthew Modine Noah Schnapp Sadie Sink Joe Keery Dacre Montgomery Sean Astin Paul Reiser
Composer ( s ) Kyle Dixon Michael Stein Country of origin United States Original language ( s ) English No. of seasons No.
</item 17>

<item 18>
Stranger Things
Esquire . Retrieved August 4 , 2016 . Jump up ^ Nyren , Erin ( May 31 , 2017 ) . `` Mark Steger on Portraying the Monster in ' Stranger Things ' '' . Variety .
Retrieved June 7 , 2017 . Jump up ^ Randall , Kayla ( November 2016 ) . `` Two young Louisiana actors are featured in two buzzed - about Netflix shows '' . 225
Baton Rouge . Retrieved March 5 , 2017 . Jump up ^ Kubai , Andy ( August 19 , 2016 ) . `` ' Stranger Things ' Real Life Conspiracy and Occult Connections '' .
Screenrant.com . Retrieved August 22 , 2016 . ^ Jump up to : Stack , Tim ( October 27 , 2017 ) . `` Meet the mysterious Stranger Things 2 character at the heart
of Eleven 's episode '' . Entertainment Weekly . Retrieved October 30 , 2017 . ^ Jump up to : Schwindt , Oriana ( November 18 , 2016 ) .
</item 18>

<item 19>
Stranger Things
Her wrist tattoo marks her as `` 008 . '' At the Hawkins arcade , Will has a vision of the Upside Down . Murray Bauman describes an elaborate conspiracy theory
to Hopper . Hopper investigates a blight on Bob Merril 's pumpkin patch . Mr. Clarke introduces a new girl named Maxine ( `` Max '' ) to his class . At Hawkins
Lab , Owens examines Will . He tells Joyce that Will is experiencing posttraumatic stress disorder . Nancy and Steve have dinner with Barb 's parents , who are
selling their house to pay for Bauman 's investigation into Barb 's disappearance . Mike tries to contact with Eleven , still believing she is alive even 352
days after her disappearance . Dustin hears a noise from the trashcan outside his home , and Will has a vision of an enormous spidery creature in the Upside
Down . Hopper goes home to a cabin in the woods , where Eleven accuses him of being late .
</item 19>

<item 20>
Stranger Things
As Brenner cradles her , the monster attacks , apparently killing him . The boys hide Eleven in a classroom . The monster corners them , but Eleven pins it
against a wall . She says goodbye to Mike , disintegrates the monster , and vanishes . Will is hospitalized and reunited with his mother , brother , and friends
. Hopper is reluctantly picked up by a black car . One month later , Nancy and Steve are back together , and both are friends with Jonathan . Hopper leaves Eggo
waffles and other food in a box in the woods . Will coughs up a slug - like creature and has a vision of the world as the Upside Down , but he hides this from
his family . Season 2 ( 2017 ) No . overall No. in season Title Directed by Written by Original release date 9 `` Chapter One : MADMAX '' The Duffer Brothers
The Duffer Brothers October 27 , 2017 ( 2017 - 10 - 27 ) On October 28 , 1984 , Kali and her gang use her psychic powers to escape the police . Her wrist tattoo
marks her as `` 008 . ''
</item 20>
=== END ITEM id=31886f91ce65ea95 ===

=== ITEM id=1794ec91a49059b3 ===
Gold sentences and facts:
Sentence 0: "For the sedan variant of the car, see Volvo S40."
  Fact 0.0: The sedan variant of the car is described under Volvo S40.
Sentence 1: The Volvo S40 is a compact luxury car marketed and produced by the Swedish manufacturer Volvo Cars from 1995 to 2012 across two generations.
  Fact 1.0: The Volvo S40 is a compact luxury car.
  Fact 1.1: The Volvo S40 is marketed by Volvo Cars.
  Fact 1.2: The Volvo S40 is produced by Volvo Cars.
  Fact 1.3: Volvo Cars is a Swedish manufacturer.
  Fact 1.4: The Volvo S40 was marketed and produced from 1995 to 2012.
  Fact 1.5: The Volvo S40 spanned two generations.

Retrieved items:
<item 1>
Volvo P80 platform
The Volvo P80 platform was a Swedish mid-size unibody automobile platform developed and produced by Volvo Cars.

 It was in use from 1991 to 2005.

 It is designed for different wheelbases in front-wheel drive configurations and was adapted to all wheel drive.

 It debuted with the 1991 Volvo 850 and again in autumn 1996 with the Volvo 850 AWD.

 Although heavily modified by TWR, the same basic chassis was used as the underpinnings for the C70.

 After the model year 2000 most P80 models were replaced by their P2 successors, with the exception of the C70 convertible which remained in production until
2005.

 A total of 1,360,522 cars based on this platform were built.
</item 1>

<item 2>
Volvo V50
"For the sedan variant of the car, see Volvo S40."
</item 2>

<item 3>
Volvo S70
The Volvo S70 was a compact executive car produced by Volvo Cars from 1996 to 2000.

 The S70 was essentially a facelifted 850 saloon.

 The S70 was replaced with the Volvo S60.
</item 3>

<item 4>
Volvo S90
The Volvo S90 is an executive sedan manufactured and marketed by Swedish automaker Volvo Cars since 2016.

 Its estate variant is called the Volvo V90.
</item 4>

<item 5>
Volvo 850
The Volvo 850 is a compact executive car that was produced by the Swedish manufacturer Volvo Cars from 1991 to 1996.

 Designed by Jan Wilsgaard it was available in saloon and estate body styles.

 The 850 was the first front-wheel drive vehicle from Volvo to be sold in North America and also the first all-wheel drive Volvo.

 The range was replaced for 1997 by the Volvo S70 and Volvo V70.
</item 5>

<item 6>
Volvo 300 Series
The Volvo 300 Series is a rear wheel drive small family car sold as both a hatchback and (later) a conventional saloon from 1976 to 1991.

 It was launched in the Netherlands shortly after Volvo acquired a major stake in the passenger car division of DAF in 1973.

 The series consisted of the Volvo 340 (previously 343/345) and the later Volvo 360.
</item 6>

<item 7>
SAIC-GM-Wuling, a SAIC/GM/Wuling joint venture based in Liuzhou, sells low-cost Wuling and Baojun vehicles; sales reached 1.445 million in 2012. Volvo’s
front-engined B609/B6F/B6FA midibus chassis ran from 1976–87. Volvo Car Gent, Volvo Cars’ Belgian plant, handles welding, painting and assembly and became
Flanders’ sole car factory in 2014. Xi’an
</item 7>

<item 8>
Volvo FH
The Volvo FH is a heavy truck range produced by Swedish truck manufacturer Volvo Trucks.

 Introduced in late 1993 as FH12 and FH16, production still continues with the now the second generation of FH range model lineup.

 FH stands for Forward control High entry where numbers denominate engine capacity in litres.

 The FH range is one of the most successful truck series ever having sold more than 400,000 units worldwide.
</item 8>

<item 9>
Volvo SI6 engine
Volvo designed the SI6 ("short inline 6") straight-6 automobile engine for use in 2007 models.

 An evolution of the company's long-used straight-5 Volvo Modular engine, which itself is an evolution of the Volvo B6304 straight six engine, the SI6 can be
mounted transversely for front wheel drive or all wheel drive applications.

 Despite the added cylinder and displacement, the engine remains compact, and is in fact 1 mm shorter than the previous straight-5.

 The engine was initially offered in two displacements — a 3.0 L turbocharged version and a 3.2 L naturally aspirated version.

 Both offered variable cam timing, though only the turbo version varies both the intake and exhaust valves.

 On top of the variable cam timing used on the intake cam of the naturally aspirated engine it also had variable valve lift by using Cam Profile Switching
(CPS).
</item 9>

<item 10>
Volvo P2 platform
The Volvo P2 platform is a global full-size unibody automobile platform developed and produced by Volvo.

 It is designed for single wheelbases and is adaptable to front- or all wheel drive configurations.

 It was developed by the automaker before its 1999 acquisition by Ford Motor Company, and debuted with the 1998 Volvo S80.
</item 10>

<item 11>
Volvo B6F
Volvo B609, Volvo B6F and Volvo B6FA were a series of front-engined midibus chassises manufactured by Volvo between 1976 and 1987.

 Its predecessor, the B54 was not a success, while the interim replacement, the BB57 was too large, so in 1976 Volvo launched the B609, which was in many ways
just a Volvo F6 truck chassis without the cab, which meant it had the engine mounted on top of the front axle.

 In 1978 it was replaced by the B6F, which was built in the same way, but a bit more adapted to bus needs.

 Volvo also introduced the B6FA, which was a more conventional front-engined chassis, and a bit larger too.

 While the B6F had max gross weight of 9.3 tonnes the B6FA would manage 12 tonnes.

 While production of the smaller B6F ended in 1982, the B6FA lasted until 1987.
</item 11>

<item 12>
Volvo Car Gent
Volvo Car Gent (until 2007 known as Volvo Cars Europe Industry N.V.) is an automobile manufacturer located in the port district of Ghent in western Belgium.

 In recent years, the Ghent plant has become the largest Volvo plant in terms of the number of cars produced.

 The company is a wholly owned subsidiary of the Swedish automaker, Volvo Personvagnar AB (Volvo Cars).

 Legally it is part of Volvo Car Belgium NV.

 Its activities comprise welding, painting and final assembly.

 The plant became the only car manufacturing plant in Flanders after Ford Genk closed at the end of 2014.
</item 12>

<item 13>
Volvo’s 480 (1986–95), its first front-wheel-drive car, shared components with the Dutch-built 440 hatchback and 460 sedan (1987–96). The rear-wheel-drive 300
Series (1976–91) comprised 340/343/345 and 360 models. The luxury 164 (1968–75) was a six-cylinder sedan; 46,008 were built. Volvo’s compact transverse SI6
straight-six debuted in 200
</item 13>

<item 14>
The 2001–02 Volvo Ocean Race was the event’s eighth edition and first under Volvo sponsorship and its new name. Stopovers in Germany, France and Sweden and a
revised points system aimed to keep competition close through the final leg. Volvo models described include the S40 (1995–2012), S90 (since 2016), C30
(2006–13), 850 (1991–96) and S70 (1996–2000); the V50 is
</item 14>

<item 15>
Volvo Halifax Assembly
The Volvo Halifax Assembly Plant located in Halifax, Nova Scotia was opened on 11 June 1963 by Prince Bertil.

 It was the first assembly plant Volvo opened outside of Sweden and the first non-domestic auto plant in North America.

 Volvo decided to open to the plant to bypass hefty North American import tariffs on foreign goods and to capitalize on the newly signed Canadian/American Auto
Pact.

 The plant was operated by Volvo Canada Limited (now Volvo Cars of Canada Corporation) in Toronto, Ontario and bridged the gap between Volvo of North America
(Rockleigh, New Jersey), Volvo headquarters and the flagship Torslanda plant in Gothenburg.
</item 15>

<item 16>
Volvo C30
The Volvo C30 is a near-luxury compact hatchback, manufactured and marketed by Volvo Cars for model years 2006-2013, available across its single generation as a
three-door hatchback.

 Powered by inline-four and straight-five engines, the C30 is variant of the Volvo S40/V50/C70 range, sharing the same Ford C1/Volvo P1 platform.

 Volvo marketed the C30 as a premium hatchback / sports coupe.
</item 16>

<item 17>
Volvo 480
The Volvo 480 is a compact car that was produced in Born, Netherlands, by Volvo from 1986 to 1995.

 It was the first front-wheel drive car made by the automaker.

 The 480 was available in only one body style on a automobile platform related to the Volvo 440/460 five door hatchback and four door sedan models.
</item 17>

<item 18>
Volvo S40
The Volvo S40 is a compact luxury car marketed and produced by the Swedish manufacturer Volvo Cars from 1995 to 2012 across two generations.
</item 18>

<item 19>
Volvo 164
The Volvo 164 is a 4-door, 6-cylinder luxury sedan unveiled by Volvo at the Paris Motor Show early in October 1968 and first sold as a 1969 model.

 46,008 164s were built before the car was superseded by the 264 in 1975.

 The 164 was Volvo's first venture into the luxury segment since the end of PV 60 production in 1950, and was the first six-cylinder Volvo since the PV800 last
produced in 1958.
</item 19>

<item 20>
Volvo 440/460
The Volvo 440 and 460 are versions of a small family car produced by the Swedish manufacturer Volvo between 1987 and 1996.

 The 440 was introduced in 1987, whilst the 460 followed in 1989.

 They were built at the NedCar factory in Born, The Netherlands.

 The 440 was a five door front wheel drive hatchback and the 460 a saloon.

 They shared many components with the already successful Volvo 480, including floorpan, front and rear suspension, engines, transmission and braking systems.
</item 20>
=== END ITEM id=1794ec91a49059b3 ===

=== ITEM id=e8d06a43eb3f14d6 ===
Gold sentences and facts:
Sentence 0: Dana Robins Ivey (born August 12, 1941) is an American actress.
  Fact 0.0: Dana Robins Ivey was born on August 12, 1941.
  Fact 0.1: Dana Robins Ivey is an American actress.
Sentence 1: Two Weeks Notice is a 2002 Australian-American romantic comedy film starring Hugh Grant and Sandra Bullock.
  Fact 1.0: Two Weeks Notice is a 2002 film.
  Fact 1.1: Two Weeks Notice is an Australian-American film.
  Fact 1.2: Two Weeks Notice is a romantic comedy film.
  Fact 1.3: Two Weeks Notice stars Hugh Grant.
  Fact 1.4: Two Weeks Notice stars Sandra Bullock.

Retrieved items:
<item 1>
The collection spans films and TV from 1947–2010: Bruce Willis’s dramas, action comedies and thrillers include *In Country* (Golden Globe-nominated), *Last Man
Standing* (a *Yojimbo* remake), *The Whole Nine Yards* and *Cop Out*. Other highlights: *The Bears and I*; teen comedies *Can’t Buy Me Love* and *The Night
Before*; *The Country Girl* (Oscar-winning screenplay
</item 1>

<item 2>
Dana Brown
Dana Brown (born December 11, 1959 in Dana Point, California) is an American surfer and filmmaker, and is the oldest son of filmmaker Bruce Brown.

 His films include "The Endless Summer Revisited" (2000) which is made up of unused footage from "The Endless Summer" (1964) and "The Endless Summer II" (1994),
as well as some original interviews with the stars of those films.

 His first all-original film was "Step Into Liquid" (2003) followed by a documentary on the Baja 1000 titled "Dust to Glory" (2005).

 In 2009, he debuted a new film called "Highwater" during the 100th anniversary of the Santa Monica Pier; the film follows life on the North Shore and the
surfers who compete in the Vans Triple Crown of Surfing.

 In 2014, the movie "On Any Sunday, The Next Chapter" continues the saga of motocross documentaries which began with the 1972 Academy Award for Documentary
Feature nominated film "On Any Sunday" (1971).
</item 2>

<item 3>
Middle of Nowhere (2012 film)
Middle of Nowhere is a 2012 independent feature film written and directed by Ava DuVernay and starring Emayatzy Corinealdi, David Oyelowo, Omari Hardwick and
Lorraine Toussaint.

 The film was the winner of the Directing Award for U.S. Dramatic Film at the 2012 Sundance Film Festival.
</item 3>

<item 4>
Dana Ivey
Dana Robins Ivey (born August 12, 1941) is an American actress.

 She is a five-time Tony Award nominee for her work on Broadway, and won the 1997 Drama Desk Award for Outstanding Featured Actress in a Play for her work in
both "Sex and Longing" and "The Last Night of Ballyhoo".

 Her film appearances include "The Color Purple" (1985), "Dirty Rotten Scoundrels" (1988), "The Addams Family" (1991), "Two Weeks Notice" (2002), "Rush Hour 3"
(2007) and "The Help" (2011).
</item 4>

<item 5>
Kathryn Drysdale
Kathryn Drysdale (born December 1981) is an English actress known for her role as Grace Shelley in The West End show "The Ruling Class" opposite James Mcavoy,
as Taylor in the movie "St Trinian's", Rhoda Swartz in Mira Nair's Vanity Fair, and Louise Brooks in the BBC comedy series "Two Pints of Lager and a Packet of
Crisps" from 2001 until her departure from the show in 2009.

 She has also starred in the fourth series of the ITV sitcom "Benidorm" and as Brownwell in William Boyd's award-winning "Any Human Heart" opposite Jim
Broadbent.

 She previously worked with Broadbent on Mira Nair's feature adaptation of William Thackery's "Vanity Fair" starring Reese Witherspoon.

 She played the role of mixed-race heiress Rhoda Swartz.

 She is also known for her role as Lizzie in the drama series "Tripping Over" by Mike Bullen.

 She appeared in "Doctor Who" as Bliss in the episode "Love & Monsters".

 She currently plays Meghan Markle in season 2 of "The Windsors".
</item 5>

<item 6>
The Bears and I
The Bears and I is a 1974 American drama film directed by Bernard McEveety and written by John Whedon.

 The film stars Patrick Wayne, Chief Dan George, Andrew Duggan, Michael Ansara and Robert Pine.

 The film was released on July 31, 1974, by Buena Vista Distribution.
</item 6>

<item 7>
Two Weeks (The Office)
"Two Weeks" is the twenty-first episode of the fifth season of the television series "The Office", and the 93rd overall episode of the series.

 It originally aired on NBC in the United States on March 26, 2009.

 In this episode, Michael, who has given his two weeks' notice to Dunder Mifflin, tries to convince others in the office to quit and join him in starting a new
paper company.

 Meanwhile, Pam spends her day trying to put together the new photocopier and becomes frustrated with her job.
</item 7>

<item 8>
Moonstruck
Moonstruck is a 1987 American romantic comedy film directed by Norman Jewison and written by John Patrick Shanley.

 It is about a widowed 37-year-old Italian-American woman (Cher) who falls in love with her fiancé's (Danny Aiello) estranged, hot-tempered younger brother
(Nicolas Cage).

 Vincent Gardenia and Olympia Dukakis play supporting roles.
</item 8>

<item 9>
Studio 60’s 2006 pilot, written by Aaron Sorkin and directed by Thomas Schlamme, introduces a chaotic fictional sketch show. The Office’s “Two Weeks” (2009)
follows Michael’s planned paper-company startup and Pam’s copier struggle; its 2013 finale closes the series as episodes 200–201. Two and a Half Men ran from
2003 to 2015. Charlie Sheen’s final episode, “That Darn Priest,” preceded his
</item 9>

<item 10>
Jaimee Foxworth (born 1979) is an American actress and model best known as Judy Winslow on *Family Matters*. She later appeared in several pornographic films
under the name Crave. Dana Ivey (born 1941) is an American actress and five-time Tony nominee. She won a 1997 Drama Desk Award and appeared in films including
*The Color Purple*, *The Addams Family*, *Two Weeks Notice* and *The Help*.
</item 10>

<item 11>
Cracks (film)
Cracks is a 2009 independent drama psychological thriller film starring Eva Green, James McGovern, Juno Temple, María Valverde, and Imogen Poots, which was
released theatrically in the UK and Ireland on 4 December 2009.

 In the United States it was released by IFC Films on 18 March 2011, and premiered on Showtime in late 2011.
</item 11>

<item 12>
Dana (surname)
Dana ( or ) as a surname may have several origins.

 In England, it came from "dann", the valley of a meadow, and it may mean the dweller of that valley.

 In Continental Europe, it probably came from "Dane" (or Danish, from Denmark).

 This surname is related to Danese in Italy and it can be found mostly in the Piedmont region.

 It may also be a modification of Huguenot French origin, probably a variant of "d'Aunay", of geographical origin.

 It may be also a Gaelic patronymic, since it is a common forename in Ireland.

 Dana is a relatively common surname in the US, ranking 7161 out of 88,799 in the 1990 U.S. Census.

 Dana is also the Persian word for wisdom.
</item 12>

<item 13>
The Whole Nine Yards (film)
The Whole Nine Yards is a 2000 American-Canadian crime comedy film directed by Jonathan Lynn and starring Bruce Willis, Matthew Perry, Amanda Peet, Michael
Clarke Duncan and Natasha Henstridge.

 The title derives from a popular expression of uncertain origin.

 A sequel, "The Whole Ten Yards", was released in 2004.
</item 13>

<item 14>
Josann McGibbon
Josann McGibbon is an American screenwriter working in partnership with Sara Parriott.

 The team's first major success as a screenwriter was the early Brad Pitt film, "The Favor".

 Their biggest hits since then include "Three Men and a Little Lady" and "Runaway Bride".

 In 2007, McGibbon and Parriott co-wrote and produced the hit Debra Messing miniseries, "The Starter Wife".

 "The Starter Wife" received 10 Emmy nominations in 2007, including for best screenwriting, and won one Emmy Award.

 It was also nominated for Golden Globe and Writers Guild awards, and was then produced as a series, also on USA Network.

 McGibbon and Parriott wrote and co-produced the Disney Channel movie, "Descendants" which was directed by Kenny Ortega and premiered in July, 2015.

 On February, 2013, it won the Writers Guild of America Award in television for Outstanding Children's Long Form.

 They then wrote and executive-produced "Descendants 2", also directed by Kenny Ortega, which was simulcast on the Disney Channel, ABC, and the other cable
channels owned by Disney-ABC in July, 2017.
</item 14>

<item 15>
Rachelle Lefevre
Rachelle Lefevre ( ; born February 1, 1979) is a Canadian actress.

 She has starred in the television series "Big Wolf on Campus" and had recurring roles in "What About Brian", "Boston Legal", and "Swingtown".

 She played the vampire Victoria Sutherland in the first two films of the "Twilight" saga, before being replaced by Bryce Dallas Howard in the third
installment, "", due to scheduling conflicts with her role in the film "Barney's Version".

 In 2011, she starred in the ABC medical drama "Off the Map", followed by the CBS series "A Gifted Man" (2011–2012) and "Under the Dome" (2013–2015).
</item 15>

<item 16>
Two Weeks Notice
Two Weeks Notice is a 2002 Australian-American romantic comedy film starring Hugh Grant and Sandra Bullock.

 The film was written and directed by Marc Lawrence, who had previously scripted two other box-office hits for Bullock, "Miss Congeniality" and "Forces of
Nature".

 Although critical response was mixed, the film received a successful box office run, both in the United States and globally.
</item 16>

<item 17>
Kathryn Drysdale (born December 1981) is an English actress known for Louise Brooks in *Two Pints of Lager and a Packet of Crisps* (2001–09), roles in *Vanity
Fair*, *Benidorm*, *Any Human Heart*, *Tripping Over*, and *Doctor Who*, and Meghan Markle in *The Windsors*. *These Old Broads* is a 2001 Carrie Fisher
television film starring Debbie Reynolds, Shirley MacL
</item 17>

<item 18>
Return to the Blue Lagoon
Return to the Blue Lagoon is a 1991 American romance and adventure film starring Milla Jovovich and Brian Krause, produced and directed by William A. Graham.

 The film is a sequel to "The Blue Lagoon" (1980).

 The screenplay by Leslie Stevens was based on the novel "The Garden of God" by Henry De Vere Stacpoole.

 The original music score was composed by Basil Poledouris.

 The film's closing theme song "A World of Our Own" is performed by Surface featuring Bernard Jackson.

 The music was written by Barry Mann, and the lyrics were written by Cynthia Weil.
</item 18>

<item 19>
The entries survey theatre, film and literary figures/works: Boucicault’s 1860 Irish melodrama *The Colleen Bawn*; director Jules Wright and actress-filmmaker
Laura Bayley; films including *Summer Holiday*, *Trio*, *Julia*, *The King and I*, and *Anna and the King of Siam*; and plays by Lillian Hellman, Steven Dietz,
Aphra Behn, John Burgoyne, and Thornton
</item 19>

<item 20>
Canadian actress Rachelle Lefevre starred in *Big Wolf on Campus*, played Victoria in the first two *Twilight* films, and appeared in *Off the Map*, *A Gifted
Man*, and *Under the Dome*. American actress Gloria Garayua debuted in *Fun with Dick and Jane* and had roles in *Grey’s Anatomy*, *Cougar Town*, and *How to
Get Away with Murder*. Zooey Deschanel’s films include *Almost Famous*, *All
</item 20>
=== END ITEM id=e8d06a43eb3f14d6 ===

=== ITEM id=30147d3975580e70 ===
Gold sentences and facts:
Sentence 0: `` A Whiter Shade of Pale '' is the debut single by the British rock band Procol Harum , released 12 May 1967 . The single reached number one in the UK Singles Chart on 8 June 1967 and stayed there for six weeks . Without much promotion , it reached number 5 on the Bilboard pop chart in the United States . One of the anthems of the 1967 Summer of Love , it is one of fewer than 30 singles to have sold over 10 million copies worldwide .
  Fact 0.0: "A Whiter Shade of Pale" is the debut single by the British rock band Procol Harum.
  Fact 0.1: "A Whiter Shade of Pale" was released on 12 May 1967.
  Fact 0.2: "A Whiter Shade of Pale" reached number one in the UK Singles Chart on 8 June 1967.
  Fact 0.3: "A Whiter Shade of Pale" stayed at number one in the UK Singles Chart for six weeks.
  Fact 0.4: Without much promotion, "A Whiter Shade of Pale" reached number 5 on the Billboard pop chart in the United States.
  Fact 0.5: "A Whiter Shade of Pale" is one of the anthems of the 1967 Summer of Love.
  Fact 0.6: "A Whiter Shade of Pale" is one of fewer than 30 singles to have sold over 10 million copies worldwide.

Retrieved items:
<item 1>
A Whiter Shade of Pale
ISBN 978 - 0 - 19 - 280650 - 5 . Jump up ^ `` ' A Whiter shade of pale ' in common parlance '' . Retrieved 23 June 2009 . Jump up ^ `` The Snowclones Database
'' . Archived from the original on 22 June 2009 . Retrieved 29 June 2009 . Jump up ^ Pullum , Geoffrey K ; Liberman , Mark ( 2006 ) . Far from the Madding
Gerund and Other Dispatches from the Language Log . Wilsonville , Or. : William , James & Co . ISBN 978 - 1 - 59028 - 055 - 3 . Jump up ^ Moore , A. , speaking
on BBC Radio 4 programme , Soul Music , 11 April 2018 . http://www.bbc.co.uk/programmes/p063z3s5 Jump up ^ Stoppard , T. ( 1982 , p. 74 ) The Real Thing .
London , Faber and Faber .
</item 1>

<item 2>
A Whiter Shade of Pale
Compilation albums Super Hits The Greatest Hits The Ultimate Box Tops The Best of the Box Tops - Soul Deep Songs `` The Letter '' `` A Whiter Shade of Pale ''
`` Neon Rainbow '' `` Cry Like a Baby '' `` You Keep Me Hangin ' On '' Related articles Big Star Bell Records Sundazed Records Retrieved from ``
https://en.wikipedia.org/w/index.php?title=A_Whiter_Shade_of_Pale&oldid=838173310 '' Categories : Procol Harum songs 1967 singles Brit Award for British Single
Debut singles UK Singles Chart number - one singles Number - one singles in Germany Number - one singles in Australia Number - one singles in New Zealand Irish
Singles Chart number - one singles Deram Records singles Arista Records singles Songs with lyrics by Keith Reid Song recordings produced by Denny Cordell Shorty
Long songs Annie Lennox songs R.B. Greaves songs The Box Tops songs Songs written by Gary Brooker Proto - prog songs Hidden categories : CS1 maint : BOT :
original - url status unknown CS1 Dutch - language sources ( nl ) Articles with hAudio microformats All articles with unsourced statements Articles with
unsourced statements from July 2017 Singlechart usages for Flanders Singlechart
</item 2>

<item 3>
A Whiter Shade of Pale
Contents ( hide ) 1 Recording and personnel 2 Lyrics 3 Composition 4 Release and reception 5 Promotional films 6 Authorship lawsuit 7 Chart performance 7.1
Weekly singles charts 7.2 Year - end charts 8 Annie Lennox version 8.1 Charts 9 References 10 Sources 11 External links Recording and personnel ( edit ) The
song was performed and recorded at Olympic Sound Studios in London , England , with Gary Brooker providing the vocals and piano , Matthew Fisher on a Hammond M
- 102 organ , David Knights on bass and Ray Royer on guitar . Drums were by session drummer Bill Eyden . A few days later , the song was re-recorded with the
band 's then newly recruited drummer Bobby Harrison , but that version was discarded , and one of the original mono recordings was chosen for release . Producer
for the record was Denny Cordell , and Keith Grant was the sound engineer . The song was included on the US release of the Procol Harum album , in September
1967 , but not on the later UK version . Lyrics ( edit ) Reid got the title and starting point for the song at a party .
</item 3>

<item 4>
Released in 1967, “A Whiter Shade of Pale” became a Summer of Love anthem, topping charts in several countries with its Bach-inspired organ, soulful vocals and
enigmatic lyrics. It reached No. 5 in the US and reportedly sold over 10 million copies worldwide. Honours include the 1977 Brit Award (shared with Queen’s
“Bohemian Rhapsody”), Grammy Hall of Fame induction (1998), Rolling Stone’s No. 57 ranking (200
</item 4>

<item 5>
A Whiter Shade of Pale
`` A Whiter Shade of Pale '' has continued to receive critical acclaim . Along with Queen 's `` Bohemian Rhapsody '' , `` A Whiter Shade of Pale '' was jointly
recognised as `` The Best British Pop Single 1952 -- 1977 '' at the BRIT Awards , part of Elizabeth II 's Silver Jubilee . In 1998 the song was inducted into
the Grammy Hall of Fame . In 2004 , it appeared at number 57 on Rolling Stone magazine 's list of the `` 500 Greatest Songs of All Time '' . British TV station
Channel 4 placed the song at number 19 in its chart of `` The 100 Greatest No. 1 Singles '' . In 2018 , the song was inducted into the Rock and Roll Hall of
Fame in a new category for singles . Promotional films ( edit ) One of the clips for the song was filmed at Witley Court , part of which was gutted by fire in
1937 . The first promotional clip for `` A Whiter Shade of Pale '' was shot in the ruins of Witley Court in Worcestershire , England .
</item 5>

<item 6>
“A Whiter Shade of Pale” is Procol Harum’s debut single, released on 12 May 1967 by Deram and later included on the band’s debut album. Recorded at London’s
Olympic Sound Studios, the 4:03 baroque-pop song was written by Gary Brooker, Keith Reid and Matthew Fisher, and produced by Denny Cordell; its B-side was “Lime
Street Blues.” It topped the UK chart for six weeks and reached No. 5 in
</item 6>

<item 7>
A Whiter Shade of Pale
A Whiter Shade of Pale - wikipedia A Whiter Shade of Pale Jump to : navigation , search `` A Whiter Shade of Pale '' A-side label of the UK vinyl single Single
by Procol Harum from the album Procol Harum B - side `` Lime Street Blues '' Released 12 May 1967 Format 7 - inch record Recorded Olympic Sound Studios , London
Genre Baroque pop Length 4 : 03 Label Deram Songwriter ( s ) Gary Brooker , Keith Reid , Matthew Fisher Producer ( s ) Denny Cordell Procol Harum singles
chronology `` A Whiter Shade of Pale '' ( 1967 ) `` Homburg '' ( 1967 ) `` A Whiter Shade of Pale '' ( 1967 ) `` Homburg '' ( 1967 ) `` A Whiter Shade of Pale
'' is the debut single by the British rock band Procol Harum , released 12 May 1967 . The single reached number one in the UK Singles Chart on 8 June 1967 and
stayed there for six weeks . Without much promotion , it reached number 5 on the Bilboard pop chart in the United States .
</item 7>

<item 8>
A Whiter Shade of Pale
Lyrics ( edit ) Reid got the title and starting point for the song at a party . He overheard someone at the party saying to a woman , `` You 've turned a whiter
shade of pale '' , and the phrase stuck in his mind . The original lyrics had four verses , of which only two are heard on the original recording . The third
verse has been heard in live performances by Procol Harum , and more seldom also the fourth . The author of Procol Harum : Beyond the Pale , Claes Johansen ,
suggests that the song `` deals in metaphorical form with a male / female relationship which after some negotiation ends in a sexual act '' . This is supported
by Tim de Lisle in Lives of the Great Songs , who remarks that the lyrics concern a drunken seduction , which is described through references to sex as a form
of travel , usually nautical , using mythical and literary journeys . Other observers have also commented that the lyrics concern a sexual relationship .
</item 8>

<item 9>
A Whiter Shade of Pale
live video from Eagle Rock Entertainment 's official channel on YouTube `` A Whiter Shade of Pale '' Scopitone film on YouTube Preceded by `` Silence is Golden
'' by The Tremeloes UK Singles Chart number one single 8 June 1967 -- 18 July 1967 ( six weeks ) Succeeded by `` All You Need Is Love '' by The Beatles Preceded
by `` Black Velvet Band '' by Johnny McEvoy Ireland 1967 number one single 22 June 1967 -- 19 July 1967 ( five weeks ) Succeeded by `` Black Velvet Band '' by
Johnny McEvoy Preceded by `` This is My Song '' by Petula Clark Australia 1967 number one single 8 July 1967 -- 28 July 1967 ( three weeks ) Succeeded by `` All
You Need is Love / Baby ,
</item 9>

<item 10>
The material surveys “A Whiter Shade of Pale” and Procol Harum through books, articles, broadcasts, chart records, and cultural commentary. Released by Deram on
12 May 1967, the song topped the UK chart for six weeks, became a Summer of Love anthem, and was noted for its Bach-inspired organ and enigmatic lyrics. Matthew
Fisher’s co-authorship and future royalties were ultimately upheld by the House of Lords in 2009. The sources also cover honors,
</item 10>

<item 11>
A Whiter Shade of Pale
Its unusually allusive and referential lyrics are much more complex than most lyrics of the time ( for example , the chorus focuses on Chaucer 's `` The Miller
's Tale '' ) . Thus , this piece can be considered an early example of progressive rock . The phrase a whiter shade of pale has since gained widespread use in
the English language , noticed by several dictionaries . As such , the phrase is today often used in contexts independent of any consideration of the song . It
has also been heavily paraphrased , in forms like `` an Xer shade of Y '' , to the extent that it has been recognised as a snowclone -- a type of cliché and
phrasal template . Composition ( edit ) The song 's distinctive , Bach - inspired organ part was played on a Hammond M102 . The song is in moderate time in C
major and is characterised by the bassline moving stepwise downwards in a repeated pattern throughout . In classical music this is known as a ground bass . The
harmonic structure is identical for the organ melody , the verse and the chorus , except that the chorus finishes with a cadence .
</item 11>

<item 12>
Released by Deram in the UK on 12 May 1967, “A Whiter Shade of Pale” reached number one within two weeks and stayed there for six weeks. Its allusive lyrics,
including references to Chaucer’s “The Miller’s Tale,” were unusually complex for the era and helped mark it as an early progressive-rock song. The title phrase
became a widely used expression and a snowclone template. Musically, its Hammond M102 organ melody, Bach-inspired but not directly
</item 12>

<item 13>
A Whiter Shade of Pale
In his 1981 article on the musical and societal developments of 1967 , for The History of Rock , sociomusicologist Simon Frith described `` A Whiter Shade of
Pale '' as the year 's `` most distinctive single '' , through its combination of `` white soul vocal and a Bach organ exercise '' and enigmatic lyrics that ``
hinted at a vital secret open only to people in the right , drug - determined , state of mind '' . In the United States , the single reached number 5 on the
Billboard Hot 100 and sold over 1 million copies . It also peaked at number 22 on the soul charts there . In the Netherlands , the song entered the chart at
number 1 in June 1967 and again reached number 1 in July 1972 . A May 1972 re-release on Fly Records stayed in the UK charts for a total of 12 weeks and peaked
at number 13 . `` A Whiter Shade of Pale '' has continued to receive critical acclaim .
</item 13>

<item 14>
A Whiter Shade of Pale
ISBN 978 - 1 - 4549 - 2052 - 6 . External links ( edit ) Lyrics of this song at MetroLyrics A Whiter Shade of Pale : authorised lyrics of all four verses ``
Procol Harum : The ultimate tale of A Whiter Shade Of Pale '' , article on the song 's 40th anniversary , from Classic Rock magazine Bill Eyden Obituary Procol
Harum -- A Whiter Shade Of Pale ,
</item 14>

<item 15>
“A Whiter Shade of Pale” reached No. 1 within two weeks, topping the UK chart for six weeks (8 June–18 July 1967), alongside *Sgt. Pepper*’s album-chart
success. Commentators linked its arrival to Britain’s Summer of Love; John Lennon and Paul McCartney admired its wordplay and Baroque sound. The song also
resonated with youth seeking spiritual meaning outside traditional religion. It topped Ireland’s chart for five weeks and Australia’s for three.
</item 15>

<item 16>
Annie Lennox’s 1995 “A Whiter Shade of Pale” charted internationally, reaching its highest listed positions in Scotland (No. 11), Belgium’s Wallonia chart and
France (No. 16/17), and the UK (No. 16). It also placed in Australia, Canada, Europe, Ireland, the Netherlands, Switzerland, Germany, and US sales charts. The
entry cites chart archives and sources including Harvey Kubernik’s *1967: A Complete
</item 16>

<item 17>
Procol Harum recorded “A Whiter Shade of Pale” at London’s Olympic Sound Studios, with Gary Brooker on vocals and piano, Matthew Fisher on Hammond organ, David
Knights on bass, Ray Royer on guitar, and session drummer Bill Eyden. Produced by Denny Cordell, it was released in 1967 using an original mono take. Keith Reid
drew its title from a party remark. Only two of four verses appeared on the recording. Its evocative, loosely rh
</item 17>

<item 18>
A Whiter Shade of Pale
5 August 2011 . Retrieved 21 February 2012 . Jump up ^ `` Whiter Shade ' most played ' song '' . BBC News . 13 April 2009 . Retrieved 21 February 2012 . Jump up
^ `` Procol Harum Shades Rivals in UK Survey '' . Retrieved 21 February 2012 . Jump up ^ The BRITs 1977 `` . Brits.co.uk . Retrieved 20 October 2012 . Jump up ^
Grammy Hall of Fame Award Grammy.org Retrieved 30 October 2012 . Jump up ^ `` A Whiter Shade of Pale Versions -- Martin 's Collection '' . Retrieved 21 February
2012 . Jump up ^ `` A Whiter Shade of Pale Versions -- Martin 's Collection ( archive ) '' . Archived from the original on 15 October 2004 . Retrieved 9
November 2017 . CS1 maint : BOT : original - url status unknown ( link ) Jump up ^ `` Cover versions of Procol Harum songs '' . Retrieved 9 November 2017 .
</item 18>

<item 19>
A Whiter Shade of Pale
In two weeks it reached number 1 , where it stayed for six weeks . Writing in 2005 , Jim Irvin of Mojo said that its arrival at number 1 on 8 June 1967 , on the
same day that the Beatles ' Sgt . Pepper 's Lonely Hearts Club Band topped the national albums chart , marked the start of the Summer of Love in Britain .
According to music journalist and author Harvey Kubernik , in the context of the Summer of Love , `` A Whiter Shade of Pale '' was the `` one song ( that )
stood above all others , its Everest - like status conferred by no less than John Lennon and Paul McCartney , who were enthralled by the Chaucerian wordplay and
heavenly Baroque accompaniment '' . Kubernik also writes that , amid the search for higher consciousness during the flower power era , the song `` galvanised a
congregation of disaffected youth dismissive of traditional religion but anxious to achieve spiritual salvation '' .
</item 19>

<item 20>
A Whiter Shade of Pale
One of the anthems of the 1967 Summer of Love , it is one of fewer than 30 singles to have sold over 10 million copies worldwide . With its Bach - derived
instrumental melody , soulful vocals , and unusual lyrics -- by the song 's co-authors Gary Brooker , Keith Reid and Matthew Fisher -- `` A Whiter Shade of Pale
'' reached No. 1 in several countries when released in 1967 . In the years since , it has become an enduring classic . It was the most played song in the last
75 years in public places in the UK ( as of 2009 ) , and the United Kingdom performing rights group Phonographic Performance Limited in 2004 recognised it as
the most - played record by British broadcasting of the past 70 years . Also in 2004 , Rolling Stone placed `` A Whiter Shade of Pale '' 57th on its list of the
500 Greatest Songs of All Time . In 1977 , the song was named joint winner ( along with Queen 's `` Bohemian Rhapsody '' ) of `` The Best British Pop Single
1952 -- 1977 '' at the Brit Awards .
</item 20>
=== END ITEM id=30147d3975580e70 ===
