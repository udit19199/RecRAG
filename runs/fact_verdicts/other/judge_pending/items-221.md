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

This file has 3 items.

=== ITEM id=bdaed09da4e0ffbc ===
Gold sentences and facts:
Sentence 0: Fortnite is set in contemporary Earth , where the sudden appearance of a worldwide storm causes 98 % of the world 's population to disappear , and zombie - like creatures rise to attack the remainder . Considered by Epic as a cross between Minecraft and Left 4 Dead , Fortnite has up to four players cooperating on various missions on randomly - generated maps to collect resources , build fortifications around defensive objectives that are meant to help fight the storm and protect survivors , and construct weapons and traps to engage in combat with waves of these creatures that attempt to destroy the objectives . Players gain rewards through these missions to improve their hero characters , support teams , and arsenal of weapon and trap schematics to be able to take on more difficult missions . The game is supported through microtransactions to purchase in - game currency that can be used towards these upgrades .
  Fact 0.0: Fortnite is set in contemporary Earth.
  Fact 0.1: A sudden appearance of a worldwide storm causes 98% of the world's population to disappear.
  Fact 0.2: Zombie-like creatures rise to attack the remainder of the population.
  Fact 0.3: Epic considers Fortnite a cross between Minecraft and Left 4 Dead.
  Fact 0.4: Fortnite has up to four players cooperating on various missions.
  Fact 0.5: The missions are on randomly generated maps.
  Fact 0.6: Players collect resources in the missions.
  Fact 0.7: Players build fortifications around defensive objectives.
  Fact 0.8: The fortifications are meant to help fight the storm and protect survivors.
  Fact 0.9: Players construct weapons and traps.
  Fact 0.10: Players engage in combat with waves of zombie-like creatures.
  Fact 0.11: The creatures attempt to destroy the objectives.
  Fact 0.12: Players gain rewards through the missions.
  Fact 0.13: Rewards are used to improve hero characters, support teams, and arsenal of weapon and trap schematics.
  Fact 0.14: The rewards help players take on more difficult missions.
  Fact 0.15: The game is supported through microtransactions.
  Fact 0.16: Microtransactions purchase in-game currency.
  Fact 0.17: In-game currency can be used towards these upgrades.
Sentence 1: Fortnite was first revealed at the 2011 Spike Video Game Awards ( VGA ) , with Epic 's former design director Cliff Bleszinski introducing a trailer for the game . Donald Mustard , creative lead at Epic , said in 2017 that this announcement was `` three weeks after we came up with the idea , before we even made the game '' . The title , which started out as an internal game jam project , represents a departure from the company 's previous work . As Bleszinski explained during the Spike event , Epic wanted to `` switch things up a little bit and do something different and fun '' with Fortnite , describing it as `` a world where you explore , you scavenge , you build and ultimately you survive . '' In an interview with Engadget , he also echoed these statements , claiming that the game would be different from the Gears of War series : `` There 's no dudebros in it ... Not that there 's anything wrong with that , right ? But creatively for the team , Gears has been amazing for us . But it 's fun to kind of stretch our wings and do something that 's a little different from the usual . '' Epic Games Vice President of Publishing Mike Fischer said in 2015 that Epic recognized that they `` announced this game too soon '' , and that its lengthy development period was due to `` very good reasons . ''
  Fact 1.0: Fortnite was first revealed at the 2011 Spike Video Game Awards (VGA).
  Fact 1.1: Epic's former design director Cliff Bleszinski introduced a trailer for the game at the 2011 Spike Video Game Awards.
  Fact 1.2: Donald Mustard, creative lead at Epic, said in 2017 that the announcement was three weeks after we came up with the idea, before we even made the game.
  Fact 1.3: Fortnite started out as an internal game jam project.
  Fact 1.4: Fortnite represents a departure from the company's previous work.
  Fact 1.5: Bleszinski said Epic wanted to switch things up a little bit and do something different and fun with Fortnite.
  Fact 1.6: Bleszinski described Fortnite as a world where you explore, you scavenge, you build and ultimately you survive.
  Fact 1.7: In an interview with Engadget, Bleszinski claimed the game would be different from the Gears of War series.
  Fact 1.8: Bleszinski said there are no dudebros in Fortnite.
  Fact 1.9: Bleszinski said Gears has been amazing for the team.
  Fact 1.10: Bleszinski said it is fun to stretch the team's wings and do something a little different from the usual.
  Fact 1.11: Epic Games Vice President of Publishing Mike Fischer said in 2015 that Epic recognized they announced this game too soon.
  Fact 1.12: Mike Fischer said the lengthy development period was due to very good reasons.

Retrieved items:
<item 1>
Fortnite
Epic 's Ed Zobrist said that as of March 2018 that the retention rates for `` Save the World '' have been high , and have grown since the release of Fortnite
Battle Royale , and the company has since improved communications with the player base , such as providing development road maps and known bug lists . Art and
design In their initial prototypes of the game , Epic had used creepier and darker designs for the husks and other enemies . Bleszinski said that they found
this to create an `` exhaustive environment '' that was too grim , and designed to take the design in a more cartoonish approach , while still remaining creepy
, so that players would enjoy spending time in the game 's world , without competing with games like DayZ . They used works from Pixar , Tim Burton , and Looney
Tunes as inspiration for the designs . Fortnite uses procedural generation to build out the maps for each mission . The game also includes an `` AI director ''
that monitors how players are progressing , and alters the challenges of the monsters it sends out to the players based on that progression , easing off if
players are having greater difficulty in surviving .
</item 1>

<item 2>
Fortnite
To help with this transition , the company brought in Tencent who had several games operating under this model . As part of this agreement , Tencent bought a
significant share of ownership in Epic Games through stock acquisition around June 2012 . The shifting of Epic 's approach through Tencent led to the departure
of some high - level staff later that year , including Bleszinski . Fortnite was seen as the spearhead for Epic 's games - as - a-service model as they
collaborated with Tencent . This caused some road bumps in the development of Fortnite , according to Mustard . Fortnite 's development was also slowed as it
was used as the testing ground for the new features of the Unreal 4 engine . By November 2013 , Epic confirmed that Fortnite would not release that year , nor
offered a target released date , though affirmed the game was still in development by several of its studios . Fortnite was a feature in the May 2014 issue of
Game Informer , revealing that the title would be released as a free - to - play game . By 2014 , Fortnite was at a `` pretty functional prototype '' with most
of the Unreal 4 engine elements smoothed out , according to Mustard .
</item 2>

<item 3>
Fortnite
Engadget . Archived from the original on October 1 , 2017 . Retrieved July 24 , 2017 . Jump up ^ Orland , Kyle ( June 8 , 2015 ) . `` Hands - on : Fortnite is
an overwhelming zombie defense experience '' . Ars Technica . Archived from the original on December 8 , 2017 . Retrieved December 7 , 2017 . Jump up ^ Yin -
Pool , Wesley ( December 12 , 2011 ) . `` Epic reveals Minecraft inspiration for Fortnite '' . Eurogamer . Archived from the original on December 1 , 2017 .
Retrieved November 29 , 2017 . Jump up ^ Rigney , Ryan ( July 12 , 2012 ) . `` First Screens : Epic 's Fortnite Is the First Unreal Engine 4 Game '' . Wired .
Archived from the original on December 22 , 2016 . Retrieved November 29 , 2017 . Jump up ^ Hafer , T.J. ( July 12 , 2012 ) .
</item 3>

<item 4>
Fortnite
Fortnite - wikipedia Fortnite Jump to : navigation , search For the battle royale version of the game , see Fortnite Battle Royale . Fortnite European box art
Developer ( s ) Epic Games People Can Fly Publisher ( s ) Epic Games Director ( s ) Darren Sugg Artist ( s ) Pete Ellis Composer ( s ) Rom Di Prisco Engine
Unreal Engine 4 Platform ( s ) Microsoft Windows macOS PlayStation 4 Xbox One iOS Release 2018 Genre ( s ) Survival Mode ( s ) Single - player , multiplayer
Fortnite is a co-op sandbox survival game developed by Epic Games and People Can Fly and published by Epic Games . The game was released as a paid - for early
access title for Microsoft Windows , macOS , PlayStation 4 and Xbox One on July 25 , 2017 , with a full free - to - play release expected in 2018 . The retail
versions of the game were published by Gearbox Publishing , while online distribution of the PC versions is handled by Epic 's launcher . Fortnite is set in
contemporary Earth , where the sudden appearance of a worldwide storm causes 98 % of the world 's population to disappear , and zombie - like creatures rise to
attack the remainder .
</item 4>

<item 5>
The citations describe Fortnite as Epic Games’ survival-horror and tower-defense franchise. After years of delays, a paid version was announced for July 2017.
The references also include Polygon’s 2014 discussion of Epic’s gaming future and an Engadget interview in which Cliff Bleszinski said Fortnite would have “no
dudebros.”
</item 5>

<item 6>
The references cover Fortnite’s development and design: Epic described the game as its first Unreal Engine 4 title in 2012 and later likened it to “Minecraft
meets Left 4 Dead.” A 2014 article explored its monster design, while a 2016 game-release calendar listed the title. All citations include publication and
archive details.
</item 6>

<item 7>
Fortnite was unveiled at the 2011 Spike Video Game Awards, only weeks after its concept emerged as an internal game-jam project. Epic envisioned a distinctive
explore, scavenge, build, and survive game, initially focused on PC for development flexibility. Epic studios and People Can Fly developed it; Tencent’s 2012
investment helped steer Epic toward games-as-a-service, contributing to staffing changes and development hurdles. Unreal Engine 4 testing delayed progress; by
2014, Fortnite was a
</item 7>

<item 8>
Fortnite began as Epic’s 2011 concept and was announced in 2012 as its first Unreal Engine 4 game, blending cooperative survival, building, scavenging, and
combat. Developed with People Can Fly, it underwent alpha and beta testing before paid early access launched July 25, 2017. Its Save the World mode has players
defend against husks; Battle Royale’s rapid success led Epic to prioritize it and shut down Paragon in 2018. Fortnite earned multiple award
</item 8>

<item 9>
Fortnite is a co-op sandbox survival game developed by Epic Games and People Can Fly, initially released in paid early access on July 25, 2017, for Windows,
macOS, PS4, and Xbox One. In Save the World, up to four players explore randomly generated maps, gather resources, craft weapons and traps, build defenses, and
fight zombie-like husks after a storm wipes out 98% of humanity. Players earn upgrades and can buy in-game currency. A separate free
</item 9>

<item 10>
The excerpt is a collection of citations about Fortnite, covering its early development and co-op building gameplay, a 2017 Halloween update, free-to-play
design, cross-console play, one million players and a new survival mode, and its inclusion in Eurogamer’s 2017 top-games list. Sources include GameSpot, PC
Gamer, Game Informer, PCGamesN, Polygon, Ars Technica, and DualShockers.
</item 10>

<item 11>
Fortnite
( July 12 , 2012 ) . `` Fortnite will be a PC exclusive and Epic 's first Unreal Engine 4 game '' . PC Gamer . Archived from the original on December 1 , 2017 .
Retrieved November 29 , 2017 . Jump up ^ McGee , Maxwell ( July 13 , 2012 ) . `` Epic 's Cliff Bleszinski and Tanya Jessen Talk Up Fortnite '' . GameSpot .
Archived from the original on February 6 , 2018 . Retrieved November 29 , 2017 . ^ Jump up to : Purchase , Robert ( September 1 , 2012 ) . `` Fortnite detailed
at PAX Prime ; Minecraft meets DayZ '' . Eurogamer . Archived from the original on December 1 , 2017 . Retrieved November 29 , 2017 . Jump up ^ Sheridan ,
Connor ( November 1 , 2013 ) . `` People Can Fly working on Fortnite , renamed Epic Games Poland '' . GamesRadar . Archived from the original on December 2 ,
2017 .
</item 11>

<item 12>
Fortnite
They further opted for personal computer exclusivity to avoid the difficulty of having to go through console certification , and as they planned to be
constantly monitoring and tweaking the game , acting as a dungeon master , the personal computer approach would allow them to do this without restrictions
normally set by console manfuctures . Bleszinski later clarified that they would not rule out release on other platforms as they developed the title . Fortnite
cosplayers at Gamescom 2017 Fortnite 's development was spread among several of Epic 's satellite studios , and was also co-developed by the Polish studio
People Can Fly , which had worked with Epic previously on earlier games , and had been fully acquired by Epic sometime in 2012 . People Can Fly were briefly
renamed Epic Games Poland in 2013 as to align with Epic 's other studios . By March 2014 , there were about 90 developers working on the game . People Can Fly
later returned to being an independent studio and their own name in 2015 , but continued to help Epic with Fortnite 's development . During Fortnite 's
development , Epic had seen the game industry shifting to games as a service model .
</item 12>

<item 13>
Fortnite
Considered by Epic as a cross between Minecraft and Left 4 Dead , Fortnite has up to four players cooperating on various missions on randomly - generated maps
to collect resources , build fortifications around defensive objectives that are meant to help fight the storm and protect survivors , and construct weapons and
traps to engage in combat with waves of these creatures that attempt to destroy the objectives . Players gain rewards through these missions to improve their
hero characters , support teams , and arsenal of weapon and trap schematics to be able to take on more difficult missions . The game is supported through
microtransactions to purchase in - game currency that can be used towards these upgrades . A standalone mode , Fortnite Battle Royale , based on the battle
royale game genre but based on the core Fortnite gameplay , was released for the same platforms in September 2017 .
</item 13>

<item 14>
Fortnite
Epic Games Vice President of Publishing Mike Fischer said in 2015 that Epic recognized that they `` announced this game too soon '' , and that its lengthy
development period was due to `` very good reasons . '' As the game was at its very preliminary stages at the VGA reveal , the goal of this reveal was to seek
public interest in the title and potential publishing partners as to decide on the game 's release platforms and timeframe . During the July 2012 San Diego
Comic Con , Epic announced that Fortnite would be an exclusive personal computer title , and the first one to be developed by Epic using their new Unreal 4 game
engine , with a planned release in 2013 . The game 's development was originally started in the Unreal 3 engine , but as they progressed , they had seen the
opportunity to work in several of the new feature sets and scripting language offered by Unreal 4 for Fortnite , while still running on most personal computers
at that time .
</item 14>

<item 15>
Fortnite
Jump up ^ Brown , Fraser ( December 10 , 2014 ) . `` Epic pulls back the curtain ( and flesh ) on Fortnite 's monster design '' . PCGamesN . Archived from the
original on July 30 , 2017 . Retrieved July 29 , 2017 . Jump up ^ Greening , Chris ( October 22 , 2016 ) . `` Game Releases Calendar : 2016 Edition '' . Game
Music Online . Archived from the original on September 30 , 2017 . Retrieved July 16 , 2017 . Jump up ^ McWhertor , Michael ( July 12 , 2012 ) . `` Epic Games '
' Fortnite ' will be the developer 's first Unreal Engine 4 game '' . Polygon . Archived from the original on July 30 , 2017 . Retrieved August 1 , 2017 . Jump
up ^ Makuch , Eddie ( July 12 , 2013 ) . `` Epic : Fortnite is `` Minecraft meets Left 4 Dead '' `` . GameSpot . Archived from the original on March 27 , 2015 .
</item 15>

<item 16>
The sources document Fortnite’s development from its 2012 announcement as a PC-exclusive, Epic’s first Unreal Engine 4 game, through early details comparing it
to Minecraft and DayZ. People Can Fly joined development in 2013, later becoming Epic Games Poland. Epic launched a closed alpha in December 2014, held a second
alpha in March 2015, and announced a Mac version and fall beta plans in June 2015. In 2016, Epic said Fortnite remained in development
</item 16>

<item 17>
Fortnite
Fortnite was being developed alongside Paragon , which Epic announced on November 2015 . As Paragon seemed to take Epic 's focus , leaving little news about
Fortnite , CEO Tim Sweeney said in March 2016 that they were still committed to Fortnite once Paragon was launched and established , given that much of the work
on Fortnite would take time to get the right balance for gameplay . `` We figure we should start with one major successful launch and do one at a time .
Fortnite will be next . '' By June 2017 , Epic Games announced that Fortnite was now set for a 2018 release across Windows , macOS , and the PlayStation 4 and
Xbox One consoles . Leading up to this free - to - play release , the game was offered as a paid early access period starting on July 25 , 2017 for all
platforms ; players who pre-ordered Founder 's Packs were granted access to the game on July 21 . The lengthy period since the game 's alpha phases was ascribed
to developing Fortnite as a games - as - a-service model , according to creative lead Donald Mustard .
</item 17>

<item 18>
Fortnite
Development History Fortnite was first revealed at the 2011 Spike Video Game Awards ( VGA ) , with Epic 's former design director Cliff Bleszinski introducing a
trailer for the game . Donald Mustard , creative lead at Epic , said in 2017 that this announcement was `` three weeks after we came up with the idea , before
we even made the game '' . The title , which started out as an internal game jam project , represents a departure from the company 's previous work . As
Bleszinski explained during the Spike event , Epic wanted to `` switch things up a little bit and do something different and fun '' with Fortnite , describing
it as `` a world where you explore , you scavenge , you build and ultimately you survive . '' In an interview with Engadget , he also echoed these statements ,
claiming that the game would be different from the Gears of War series : `` There 's no dudebros in it ... Not that there 's anything wrong with that , right ?
But creatively for the team , Gears has been amazing for us . But it 's fun to kind of stretch our wings and do something that 's a little different from the
usual . ''
</item 18>

<item 19>
Fortnite
Kotaku . Archived from the original on January 26 , 2018 . Retrieved January 26 , 2018 . Jump up ^ Hastings , Dan ( February 16 , 2018 ) . `` Could Fortnite 's
Save The World mode be next on Epic 's kill list ? '' . VG247 . Archived from the original on February 16 , 2018 . Retrieved February 16 , 2018 . Jump up ^
Winkie , Luke ( April 3 , 2018 ) . `` How Fortnite PvE fans feel about Battle Royale taking over the game they love '' . PC Gamer . Archived from the original
on April 3 , 2018 . Retrieved April 3 , 2018 . Jump up ^ Arini , Tini ( September 12 , 2012 ) . `` The Evolution Of Fortnite To Something Less Creepy '' .
Kotaku . Archived from the original on December 1 , 2017 . Retrieved November 29 , 2017 . ^ Jump up to : Good , Owen ( July 8 , 2014 ) .
</item 19>

<item 20>
Fortnite
`` Epic Games ' New Franchise FORTnITE Blends Survival Horror With Tower Defense Strategy '' . Forbes . Archived from the original on September 30 , 2017 .
Retrieved July 24 , 2017 . Jump up ^ Markovech , Sam ( June 8 , 2017 ) . `` Fortnite 's years of delays end with not - free - to - play version coming in July
'' . Ars Technica . Archived from the original on June 8 , 2017 . Retrieved June 8 , 2017 . ^ Jump up to : McWhertor , Michael ( March 26 , 2014 ) . `` What 's
the future of games at Epic Games ? '' . Polygon . Archived from the original on June 27 , 2017 . Retrieved June 9 , 2017 . Jump up ^ Schramm , Mike ( December
11 , 2011 ) . `` Cliff B talks Fortnite : ' There 's no dudebros in it ' '' . Engadget . Archived from the original on October 1 , 2017 .
</item 20>
=== END ITEM id=bdaed09da4e0ffbc ===

=== ITEM id=43ed9c1e77141f79 ===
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
Truck stop Scandinavian Park off the A 7 Rest area Dammer Berge on the A 1 Rest areas and truck stops are marked several times , starting several kilometres in
advance , and with larger signs that often include icons announcing what kinds of facilities travellers can expect . Speed limits ( edit ) Autobahn with three
separate lanes in each direction and an emergency lane On the autobahns there is an advisory speed limit ( Richtgeschwindigkeit ) of 130 km / h ( unless
otherwise regulated by signs ) . The `` limits no longer apply '' ( Ende aller Streckenverbote ) sign , indicating a return to the default speed , while lifting
all other limits as well ( all limits are indicated by round signs with red border ) . GPS tracks colored according to speed show considerable speed differences
at an autobahn crossing Germany 's autobahns are famous for being among the few public roads in the world without blanket speed limits for cars and motorcycles
. As such , they are important German cultural identifiers , `` ... often mentioned in hushed , reverential tones by motoring enthusiasts and looked at with a
mix of awe and terror by outsiders . '' Some speed limits are implemented on different autobahns .
</item 1>

<item 2>
Autobahn
Tarek Al - Wazir , head of the Green Party in Hesse , and currently the Hessian Transport Minister has stated that `` the speed limit in Germany has a similar
status as the right to bear arms in the American debate ... At some point , a speed limit will become reality here , and soon we will not be able to remember
the time before . It 's like the smoking ban in restaurants . '' Early history ( edit ) The Weimar Republic had no federally required speed limits . The first
crossroads - free road for motorized vehicles only , now A555 between Bonn and Cologne , had a 120 km / h ( 75 mph ) limit when it opened in 1932 . In October
1939 , the Nazis instituted the first national maximum speed limit , throttling speeds to 80 km / h ( 50 mph ) in order to conserve gasoline for the war effort
. After the war , the four Allied occupation zones established their own speed limits until the divided East German and West German republics were constituted
in 1949 ; initially , the Nazi speed limits were restored in both East and West Germany .
</item 2>

<item 3>
Autobahn
The official German term is Bundesautobahn ( plural Bundesautobahnen , abbreviated BAB ) , which translates as `` federal motorway '' . The literal meaning of
the word Bundesautobahn is `` Federal Auto ( mobile ) Track '' . German autobahns have no federally mandated speed limit for some classes of vehicles . However
, limits are posted ( and enforced ) in areas that are urbanized , substandard , accident - prone , or under construction . On speed - unrestricted stretches ,
an advisory speed limit ( Richtgeschwindigkeit ) of 130 kilometres per hour ( 81 mph ) applies . While going faster is not illegal as such in the absence of a
speed limit , it can cause an increased liability in the case of an accident ; courts have ruled that an `` ideal driver '' who is exempt from absolute
liability for `` inevitable '' tort under the law would not exceed Richtgeschwindigkeit . A 2008 estimate reported that 52 % of the autobahn network had only
the advisory speed limit , 15 % had temporary speed limits due to weather or traffic conditions , and 33 % had permanent speed limits .
</item 3>

<item 4>
Autobahn
mobile cranes , tank transporters etc . ) often have a maximum design speed of 62 km / h ( 39 mph ) ( usually denoted by a round black - on - white sign with ``
62 '' on it ) , along with flashing orange beacons to warn approaching cars that they are travelling slowly . There is no general minimum speed but drivers are
not allowed to drive at an unnecessarily low speed as this would lead to significant traffic disturbance and an increased collision risk . Public debate ( edit
) German national speed limits have a historical association with war - time restrictions and deprivations , the Nazi era , and the Soviet era in East Germany .
`` Free driving for free citizens '' ( `` freie Fahrt für freie Bürger '' ) , a slogan promoted by the German Auto Club since the 1970s , is a popular slogan
among those opposing autobahn speed restrictions .
</item 4>

<item 5>
Autobahn
These limiters can be deactivated , so speeds up to 300 km / h ( 190 mph ) might arise on the German autobahn , but due to other traffic , such speeds are
generally not attainable except during certain times like between 10 p.m. and 6 a.m. or on Sundays ( when trucks drivers have to rest by law ) . Furthermore ,
there are certain autobahn sections which are known for having light traffic , making such speeds attainable during most days ( especially some of those located
in Eastern Germany ) . Most unlimited sections of the autobahn are located outside densely populated areas . Vehicles with a top speed less than 60 km / h ( 37
mph ) ( such as quads , low - end microcars , and agricultural / construction equipment ) are not allowed to use the autobahn , nor are motorcycles and scooters
with low engine capacity regardless of top speed ( mainly applicable to mopeds which are typically limited to 25 or 45 km / h anyway ) . To comply with this
limit , heavy - duty trucks in Germany ( e.g. mobile cranes , tank transporters etc . )
</item 5>

<item 6>
Autobahn
In 2006 , speeds were recorded using automated detection loops in the State of Brandenburg at two points : on a six - lane section of A9 near Niemegk with a 130
km / h ( 81 mph ) advisory speed limit ; and on a four - lane section of A10 bypassing Berlin near Groß Kreutz with a 120 km / h ( 75 mph ) mandatory limit .
</item 6>

<item 7>
Autobahn
Retrieved 14 April 2016 . Jump up ^ `` Autobahn speed limits : Germany 's love of the fast lane '' . BBC News . Retrieved 14 April 2016 . Jump up ^ `` Vorerst
kein generelles Tempolimit auf Autobahnen ( For Now , No General Speed Limit on Autobahns ) '' . Stuttgarter Zeitung. 2011 - 08 - 20 . Retrieved 2014 - 04 - 07
. Die grün - rote Landesregierung plant kein generelles Tempolimit auf den Autobahnen .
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
Autobahn
The Federal Road Research Institute ( Bundesanstalt für Straßenwesen ) solicited information about speed regulations on autobahns from the sixteen States and
reported the following , comparing the years 2006 and 2008 : Parameter 2006 2008 Change Autobahn Carriageway - Km 24,735 km 25,240 km + 505 km Advisory Limit
Only 69.2 % 65.5 % - 580 km Variable Limit ( with Advisory Maximum ) 4.2 % 4.1 % - 5 km Permanent or Conditional Speed Limit 26.7 % 30.4 % + 1,090 km Except at
construction sites , the general speed limits , where they apply , are usually between 100 km / h ( 62 mph ) and 130 km / h ( 81 mph ) ; construction sites
usually have a speed limit of 80 km / h ( 50 mph ) but the limit may be as low as 60 km / h ( 37 mph ) . In rare cases , sections may have limits of 40 km / h (
25 mph ) , or on one ramp 30 km / h ( 19 mph ) .
</item 9>

<item 10>
Autobahn
Certain stretches have lower speed limits during wet weather . Some areas have a speed limit of 120 km / h ( 75 mph ) in order to reduce noise pollution during
overnight hours ( usually 10pm -- 6am ) or because of increased traffic during daytime ( 6am -- 8pm ) . Dynamic traffic signs on an Autobahn Some limits were
imposed to reduce pollution and noise . Limits can also be temporarily put into place through dynamic traffic guidance systems that display the according
message . More than half of the total length of the German autobahn network has no speed limit , about one third has a permanent limit , and the remaining parts
have a temporary or conditional limit . Some cars with very powerful engines can reach speeds of well over 300 km / h ( 190 mph ) . Major German car
manufacturers , except Porsche , follow a gentlemen 's agreement by electronically limiting the top speeds of their cars -- with the exception of some top of
the range models or engines -- to 250 km / h ( 155 mph ) .
</item 10>
=== END ITEM id=43ed9c1e77141f79 ===

=== ITEM id=ef33735ee63268bd ===
Gold sentences and facts:
Sentence 0: The resort is the first to be built in the complex in over seven years and the fifth to be placed in the value - priced category , along with Disney 's All - Star Sports Resort , the All - Star Music Resort , the All - Star Movies Resort , and Disney 's Pop Century Resort . Family suites opened on May 31 , 2012 , and standard rooms opened on September 15 , 2012 .
  Fact 0.0: The resort is the first to be built in the complex in over seven years.
  Fact 0.1: The resort is the fifth to be placed in the value-priced category.
  Fact 0.2: The other resorts in the value-priced category are Disney's All-Star Sports Resort, the All-Star Music Resort, the All-Star Movies Resort, and Disney's Pop Century Resort.
  Fact 0.3: Family suites opened on May 31, 2012.
  Fact 0.4: Standard rooms opened on September 15, 2012.
Sentence 1: Disney 's Art of Animation Resort Location ESPN Wide World of Sports Resort Area Resort type Value resort Opened May 31 , 2012 Theme Walt Disney characters Areas Cars Finding Nemo The Lion King The Little Mermaid Rooms 984 Suites 1,120 Green lodge yes
  Fact 1.0: Disney's Art of Animation Resort is located at the ESPN Wide World of Sports Resort area.
  Fact 1.1: Disney's Art of Animation Resort is a value resort.
  Fact 1.2: Disney's Art of Animation Resort opened on May 31, 2012.
  Fact 1.3: Disney's Art of Animation Resort has a Walt Disney characters theme.
  Fact 1.4: Disney's Art of Animation Resort has areas named Cars, Finding Nemo, The Lion King, and The Little Mermaid.
  Fact 1.5: Disney's Art of Animation Resort has 984 rooms.
  Fact 1.6: Disney's Art of Animation Resort has 1,120 suites.
  Fact 1.7: Disney's Art of Animation Resort is marked as a green lodge.

Retrieved items:
<item 1>
Disney's Art of Animation Resort
The Generation Gap Bridge would have connected both halves of the resort . Originally , the land the Art of Animation Resort occupies was planned to be part of
Disney 's Pop Century Resort as part of the `` Legendary Years '' section . Several buildings were constructed for these plans , some even to the point of
adding decorative details . While one - half of Pop Century ( the `` Classic Years '' ) opened in 2003 , the other half was left abandoned following the tourism
halt after the September 11 attacks on the United States . Disney started to prepare the land for the resort in January 2010 , and construction began in the
summer of that year . At the time of this announcement on May 12 , 2010 , Disney did not say how much construction is expecting to cost , but it was mentioned
that approximately 800 jobs would be produced . When the `` Legendary Years '' buildings were first being made , a bridge named the Generation Gap Bridge was
constructed to connect both parts of Pop Century and made them accessible to each other . The bridge connects Pop Century to the Finding Nemo section of the Art
of Animation Resort . Theming ( edit ) The resort is designed `` with families in mind . ''
</item 1>

<item 2>
The text is a duplicated, partly garbled list of Disney productions: animated films from *Alice in Wonderland* (1951) through *Frozen 2* (2019);
live-action/animation hybrids such as *Mary Poppins*, *Who Framed Roger Rabbit*, and *Enchanted*; and DisneyToon Studios titles including *DuckTales the Movie*
and *A Goofy Movie*. It also names executives Edwin Catmull and Roy Conli.
</item 2>

<item 3>
Disney's Art of Animation Resort
Floridian Resort & Spa Boulder Ridge Villas at Disney 's Wilderness Lodge Copper Creek Villas & Cabins at Disney 's Wilderness Lodge Epcot Resort Area Disney 's
Beach Club Resort Disney 's BoardWalk Inn Disney 's Yacht Club Resort Star Wars Hotel Disney 's Caribbean Beach Resort None Disney 's Beach Club Villas Disney
's BoardWalk Villas Disney Riviera Resort Animal Kingdom Resort Area Disney 's Animal Kingdom Lodge Disney 's Coronado Springs Resort Disney 's All - Star
Movies Resort Disney 's All - Star Music Resort Disney 's All - Star Sports Resort Disney 's Animal Kingdom Villas Disney Springs Resort Area None Disney 's
Port Orleans Resort - French Quarter Disney 's Port Orleans Resort - Riverside None Disney 's Old Key West Resort Disney 's Saratoga Springs Resort & Spa ESPN
Wide World of Sports Resort Area None None Disney 's Art of Animation Resort Disney 's Pop Century Resort None Campsites and cabins Disney 's Fort Wilderness
Resort & Campground Residental Golden Oak at Walt Disney World Resort Non-Disney Resorts B Resort & Spa Best Western Buena Vista Palace Doubletree Four Seasons
Hilton Holiday Inn Shades of Green Walt Disney World Dolphin Walt Disney World Swan Wyndham
</item 3>

<item 4>
Alice in Wonderland (1951 film)
( 2007 ) People Executives Edwin Catmull Roy Conli Roy E. Disney Walt Disney Don Hahn Jeffrey Katzenberg John Lasseter Peter Schneider Thomas Schumacher David
Stainton Disney 's Nine Old Men Les Clark Marc Davis Ollie Johnston Milt Kahl Ward Kimball Eric Larson John Lounsbery Wolfgang Reitherman Frank Thomas Related
topics History Disney animators ' strike Disney Renaissance Methods and technologies 12 basic principles of animation Computer Animation Production System
Disney Animation : The Illusion of Life Multiplane camera Documentaries Frank and Ollie ( 1995 ) The Sweatbox ( 2001 ) Dream On Silly Dreamer ( 2005 ) Waking
Sleeping Beauty ( 2009 ) Other Disney animation units Disney Television Animation DisneyToon Studios ( WDAS unit ) Lucasfilm Animation Marvel Animation Pixar
Animation Studios Circle 7 ( defunct ) Miscellaneous Alice Comedies Laugh - O - Gram Studio List of Disney animated shorts List of Disney theatrical animated
features unproduced Oswald the Lucky Rabbit Mickey Mouse ( film series ) Silly Symphonies Once Upon a Time GND : 4478992 - 0 Retrieved from ``
https://en.wikipedia.
</item 4>

<item 5>
Disney's Art of Animation Resort
Four Seasons Hilton Holiday Inn Shades of Green Walt Disney World Dolphin Walt Disney World Swan Wyndham Coordinates : 28 ° 21 ′ 0.98 '' N 81 ° 32 ′ 54.59 '' W
﻿ / ﻿ 28.3502722 ° N 81.5484972 ° W ﻿ / 28.3502722 ; - 81.5484972 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Disney%27s_Art_of_Animation_Resort&oldid=799926127 '' Categories : Walt Disney World Hotels in Walt Disney World
Resort Hotel buildings completed in 2012 Hidden categories : Use mdy dates from September 2017 Coordinates on Wikidata Talk About Wikipedia Français Edit links
This page was last edited on 10 September 2017 , at 17 : 08 . About Wikipedia
</item 5>

<item 6>
Disney’s 1951 *Alice in Wonderland*, aimed at family audiences, earned about $2.4 million in the US and disappointed at the box office. It later aired on ABC’s
*Disneyland* in 1954 in a heavily edited version, but wasn’t theatrically re-released during Walt Disney’s lifetime. Animator Ward Kimball blamed competing
directors; Disney cited a lack of warmth in Alice. Rediscovered by college audiences as a “head film,” it was re-released
</item 6>

<item 7>
The text surveys Disney animation, naming executives and the “Nine Old Men” animators; related topics such as the Disney animators’ strike, Disney Renaissance,
animation principles, and production technologies; documentaries including *Frank and Ollie* and *Waking Sleeping Beauty*; Disney animation studios and units;
and works such as the Alice Comedies, Mickey Mouse, and *Silly Symphonies*. It also lists Saturn Award fantasy-film titles, beginning with *The Golden Voyage of
</item 7>

<item 8>
Disney's Art of Animation Resort
TheDailyDisney.com . Retrieved June 6 , 2010 . ^ Jump up to : `` More details on Disney 's Art of Animation Resort '' . TheDisneyBlog.com . Retrieved June 10 ,
2010 . Jump up ^ `` Disney 's Art of Animation Resort Unveiled `` Disney Parks Blog '' . Disneyparks.disney.go.com . May 12 , 2010 . Retrieved June 6 , 2010 .
Jump up ^ `` First look at new Art of Animation Resort concept art and rooms shown at Destination D: Walt Disney World '' . Inside the Magic . External links (
edit ) Official website Art of Animation Photo Gallery at HanBan Photos Walt Disney World Resorts Location Deluxe Moderate Value Deluxe Villa / Disney Vacation
Club Magic Kingdom Resort Area Disney 's Contemporary Resort Disney 's Grand Floridian Resort & Spa Disney 's Polynesian Village Resort Disney 's Wilderness
Lodge None None Bay Lake Tower at Disney 's Contemporary Resort Disney 's Polynesian Villas & Bungalows The Villas at Disney 's Grand Floridian Resort & Spa
Boulder Ridge Villas at Disney 's Wilderness Lodge Copper Creek Villas &
</item 8>

<item 9>
Disney's Art of Animation Resort
Theming ( edit ) The resort is designed `` with families in mind . '' It features four of Disney 's popular character themes : Cars , Finding Nemo , The Lion
King , and The Little Mermaid . Much like the other Disney Value Resorts , giant versions of various items are built around the hotel on each of the ten wings ,
such as a 35 - foot ( 11 m ) model of King Triton . In total , there are 1,984 rooms. of which 1,120 are family suites capable of housing up to six people ,
featuring living rooms and bedrooms . The remaining 864 sport the standard value layout . The resort has a total of ten buildings , as well as three themed
pools . Finding Nemo : The Finding Nemo section of the resort is themed with the ocean setting featured in the film , with underwater plant and animal
decorations throughout the buildings . This is the first area of the resort , which opened on May 31 , 2012 . Cars : The Cars section of the resort is themed
like the Cozy Cone Motel that has featured in the film .
</item 9>

<item 10>
Disney's Art of Animation Resort
The Landscape of Flavors Food Court serves omelets , pancakes , French toast , pizza , pasta , sandwiches , salads , burgers , burritos , ice cream and bakery
items . The food court seats 606 people . Pizza Delivery - pizza , sandwiches , salad , dessert and beverages are available in the evening for delivery to guest
rooms . Ink & Paint Shop - gift shop that offers a range of items from Disney souvenirs to Disney 's Art of Animation themed clothing . The store also has
grocery section that sells items including snacks , liquor , drinks , and sundries . Gallery ( edit ) Wikimedia Commons has media related to Disney 's Art of
Animation Resort . Sign at the entrance to the Art of Animation Resort Exterior of Animation Hall , central hall of the resort Swimming pool within the Finding
Nemo section of the resort References ( edit ) Jump up ^ `` Disney 's Art of Animation Resort '' . ^ Jump up to : `` New Disney hotel : Disney to build 2,000 -
room hotel dubbed Disney 's Art of Animation Resort '' . TheDailyDisney.com . Retrieved June 6 , 2010 .
</item 10>

<item 11>
Disney’s 1951 animated musical *Alice in Wonderland*, directed by Clyde Geronimi, Wilfred Jackson, and Hamilton Luske, adapts Lewis Carroll’s two Alice books.
Released July 28, it follows Alice through Wonderland, featuring songs, celebrated characters, and cuts made for pacing. Initially a box-office disappointment
and criticized for Americanizing Carroll, it later became a cult classic. The material also covers its cast, production, releases, adaptations, stage version,
Disney media, parks
</item 11>

<item 12>
A fragmented, duplicated compilation of Disney-related material: animated-feature release lists (1937–2019), Christmas films and shorts, character/voice-actor
indexes, animation history and studio topics, and *Art of Animation Resort* details. It also includes unrelated film and TV lists, a synopsis of the 1995 *Power
Rangers* movie, *Tangled* references, and fictional-character wealth rankings. Many entries are incomplete or inconsistently dated.
</item 12>

<item 13>
The Nightmare Before Christmas
E. Disney Walt Disney Don Hahn Jeffrey Katzenberg John Lasseter Peter Schneider Thomas Schumacher David Stainton Disney 's Nine Old Men Les Clark Marc Davis
Ollie Johnston Milt Kahl Ward Kimball Eric Larson John Lounsbery Wolfgang Reitherman Frank Thomas Related topics History Disney animators ' strike Disney
Renaissance Methods and technologies 12 basic principles of animation Computer Animation Production System Disney Animation : The Illusion of Life Multiplane
camera Documentaries Frank and Ollie ( 1995 ) The Sweatbox ( 2001 ) Dream On Silly Dreamer ( 2005 ) Waking Sleeping Beauty ( 2009 ) Other Disney animation units
Disney Television Animation DisneyToon Studios ( WDAS unit ) Lucasfilm Animation Marvel Animation Pixar Animation Studios Circle 7 ( defunct ) Miscellaneous
Alice Comedies Laugh - O - Gram Studio List of Disney animated shorts List of Disney theatrical animated features unproduced Oswald the Lucky Rabbit Mickey
Mouse ( film series ) Silly Symphonies Once Upon a Time Saturn Award for Best Fantasy Film The Golden Voyage of Sinbad ( 1973 ) Doc Savage : The Man of Bronze (
1974 / 75 ) The Holes ( 1976 ) Oh ,
</item 13>

<item 14>
Disney’s Art of Animation Resort is a value-priced Walt Disney World resort in Lake Buena Vista, Florida, built on land originally intended for Pop Century’s
unfinished “Legendary Years.” Its family suites opened May 31, 2012; standard rooms followed September 15. The resort has 1,984 rooms—1,120 suites sleeping up
to six and 864 standard rooms—across ten buildings themed around *Finding Nemo*, *Cars*, *The Lion King*, and *The
</item 14>

<item 15>
Disney re-released *The Nightmare Before Christmas* in 3-D on October 20, 2006, with Industrial Light & Magic assisting; it returned annually in 2007 and 2008.
Since 2010, Hollywood’s El Capitan Theatre has screened it in 4-D each October through Halloween. Home releases began on VHS in 1994 and DVD in 1997. A 2000
special-edition DVD added commentary, a making-of documentary, artwork,
</item 15>

<item 16>
The Nightmare Before Christmas
1988 ) The Little Mermaid ( 1989 ) The Rescuers Down Under ( 1990 ) Beauty and the Beast ( 1991 ) Aladdin ( 1992 ) The Lion King ( 1994 ) Pocahontas ( 1995 )
The Hunchback of Notre Dame ( 1996 ) Hercules ( 1997 ) Mulan ( 1998 ) Tarzan ( 1999 ) Fantasia 2000 ( 1999 ) Dinosaur ( 2000 ) The Emperor 's New Groove ( 2000
) Atlantis : The Lost Empire ( 2001 ) Lilo & Stitch ( 2002 ) Treasure Planet ( 2002 ) Brother Bear ( 2003 ) Home on the Range ( 2004 ) Chicken Little ( 2005 )
Meet the Robinsons ( 2007 ) Bolt ( 2008 ) The Princess and the Frog ( 2009 ) Tangled ( 2010 ) Winnie the Pooh ( 2011 ) Wreck - It Ralph ( 2012 ) Frozen ( 2013 )
Big Hero 6 ( 2014 ) Zootopia ( 2016 ) Moana ( 2016 )
</item 16>

<item 17>
The list catalogs Disney animated-universe films, from *The Many Adventures of Winnie the Pooh* (1977) through *Frozen 2* (2019), including classics such as
*The Little Mermaid*, *The Lion King*, *Mulan*, *Lilo & Stitch*, *Tangled*, and *Zootopia*. It also names live-action films with animation, including *Mary
Poppins* and *Who Framed Roger Rabbit*, plus DisneyToon Studios titles such
</item 17>

<item 18>
The references document *Tangled: The Series* through episode listings and Disney press materials, 2017–18 cable-ratings reports by Mitch Metcalf, and a 2017
*Animation Magazine* announcement that *Tangled: Before Ever After* would arrive on DVD April 11.
</item 18>

<item 19>
Disney's Art of Animation Resort
Resort buildings are themed with the movie 's characters , including Lightning McQueen , Sally , Mater , and Luigi and Guido . The second section of the resort
opened on June 18 , 2012 . The Lion King : The Lion King section of the resort features a `` natural '' setting , such as that found in the wild . The third
section of the resort opened its doors on August 10 , 2012 . The Little Mermaid : The Little Mermaid section of the resort is themed with 600 cutout objects on
resort balconies. `` Under the Sea '' decorations are incorporated throughout the section . This section of the resort has exterior walkways , where the other
sections have enclosed interior walkways between the rooms . ( This section uses a couple of buildings that were originally built for Pop Century 's ``
Legendary Years '' section before construction halted , which left them unfinished for years . ) It opened on September 15 , 2012 , as the fourth and final
section of the resort . Dining and shopping ( edit ) Landscape of Flavors - a food court selling American cuisine and deli style market items .
</item 19>

<item 20>
Disney's Art of Animation Resort
Disney 's Art of Animation resort - wikipedia Disney 's Art of Animation resort Jump to : navigation , search Disney 's Art of Animation Resort Location ESPN
Wide World of Sports Resort Area Resort type Value resort Opened May 31 , 2012 Theme Walt Disney characters Areas Cars Finding Nemo The Lion King The Little
Mermaid Rooms 984 Suites 1,120 Green lodge yes Disney 's Art of Animation Resort is a resort within Walt Disney World Resort in Lake Buena Vista , Florida . It
is located where construction on the unfinished half of Disney 's Pop Century Resort was started but later abandoned after the September 11 attacks . The resort
is the first to be built in the complex in over seven years and the fifth to be placed in the value - priced category , along with Disney 's All - Star Sports
Resort , the All - Star Music Resort , the All - Star Movies Resort , and Disney 's Pop Century Resort . Family suites opened on May 31 , 2012 , and standard
rooms opened on September 15 , 2012 . Overview ( edit ) An incomplete Pop Century Legendary Years building can be seen across the Hourglass Lake .
</item 20>
=== END ITEM id=ef33735ee63268bd ===
