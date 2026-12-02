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

=== ITEM id=d587363d7c52f315 ===
Gold sentences and facts:
Sentence 0: As a young woman , Rogue permanently absorbed the superhuman powers and the psyche of Carol Danvers , the original Ms. Marvel . This provided her with superhuman strength , stamina , durability , reflexes , speed and a 7th sense . She was able to repel bullets and fly at sub-sonic speeds , much like Ms. Marvel could . In addition , she possessed an amalgamated mutant human / Kree physiology that rendered her resistant to most toxins and poisons , with the added effect of making her virtually invulnerable .
  Fact 0.0: Rogue, as a young woman, permanently absorbed the superhuman powers of Carol Danvers.
  Fact 0.1: Rogue, as a young woman, permanently absorbed the psyche of Carol Danvers.
  Fact 0.2: Carol Danvers is the original Ms. Marvel.
  Fact 0.3: Rogue's absorption gave Rogue superhuman strength.
  Fact 0.4: Rogue's absorption gave Rogue superhuman stamina.
  Fact 0.5: Rogue's absorption gave Rogue superhuman durability.
  Fact 0.6: Rogue's absorption gave Rogue superhuman reflexes.
  Fact 0.7: Rogue's absorption gave Rogue superhuman speed.
  Fact 0.8: Rogue's absorption gave Rogue a 7th sense.
  Fact 0.9: Rogue was able to repel bullets.
  Fact 0.10: Rogue was able to fly at sub-sonic speeds.
  Fact 0.11: Rogue's ability to fly at sub-sonic speeds was much like Ms. Marvel's.
  Fact 0.12: Rogue possessed an amalgamated mutant human/Kree physiology.
  Fact 0.13: Rogue's amalgamated mutant human/Kree physiology made Rogue resistant to most toxins.
  Fact 0.14: Rogue's amalgamated mutant human/Kree physiology made Rogue resistant to most poisons.
  Fact 0.15: The added effect of Rogue's amalgamated physiology was that Rogue was virtually invulnerable.

Retrieved items:
<item 1>
Rogue (comics)
She possesses superhuman strength sufficient enough to lift well over 100 tons , as well as some degree of superhuman speed , agility , and reflexes . In
addition , Rogue is virtually invulnerable to damage and is capable of flying at high speeds . Rogue 's eyes glow in darkness and her vision extends somewhat
into the infrared spectrum , allowing her to see in the dark . Her new ionic physiology also grants her a form of immortality , protecting her from age and
disease . Natural skills ( edit ) Rogue has shown a fair knowledge of unarmed combat when in a position where she has to fight in situations where she can not
simply use her powers to knock her foe out . She has also received a degree of training from Professor X to protect herself against even subtle telepathic
attacks , this training allowing her to escape Kobik 's reprogramming of various Avengers and villains to reassemble her teammates against this new threat when
even experienced telepaths like Cable were trapped in the illusion . Rogue 's real name ( edit ) In the Going Rogue arc of her 2004 ongoing series , Rogue 's
real name is finally established as Anna Marie .
</item 1>

<item 2>
Rogue (comics)
Marvel powers 3.4 X-Treme abilities 3.5 Powerless 3.6 Sunfire powers 3.7 Wonder Man powers 3.8 Natural skills 4 Rogue 's real name 5 Collected editions 6 Other
versions 7 In other media 8 References 9 External links Publication history ( edit ) Rogue was first slated to appear in Ms. Marvel # 25 ( 1979 ) ( and artwork
for the first half of the story was completed ) , but the book 's abrupt cancellation left her original introduction story unpublished for over a decade ,
before it was printed in Marvel Super Heroes # 11 in 1992 . Rogue 's first published appearance was in Avengers Annual # 10 ( 1981 ) . She made her first X-Book
appearance in Uncanny X-Men # 158 ( 1982 ) and joined the X-Men in Uncanny X-Men # 171 ( 1983 ) . Rogue has also had two miniseries and one ongoing title .
Rogue 's real name and early history were not revealed until more than 20 years after her introduction .
</item 2>

<item 3>
Rogue (comics)
Z'Cann uses her telepathy to amplify Rogue 's capacity to assimilate memories , causing her powers to mutate . Henceforth , Rogue is able to `` recall ''
previously absorbed powers , but also finds it increasingly difficult to control which powers manifest when , typically possessing Wolverine 's healing factor
and claws , and Cyclops ' optic blasts along with her usual strength . X-Treme X-Men team ( edit ) Rogue was part of the X-Treme X-Men team led by Storm . The
team 's first mission was in search of Destiny 's Diaries ( which prophesied future events ) . During an invasion of Khan ( an alien conqueror from another
dimension ) of the island nation of Madripoor , Rogue requested that Sage use her power of jump - starting abilities to evolve Rogue to a point where she could
control all of the various powers that she has ever imprinted . Sage agreed , and Rogue became a one - woman army , able to use the powers of anyone she had
absorbed in the past all at once . During Khan 's invasion , Rogue was also confronted by Vargas who was said to be `` a new species altogether '' .
</item 3>

<item 4>
Rogue (comics)
Helicarrier to rescue Rossi . Her natural persona begins fighting to regain control , and for several minutes Rogue rapidly switches back and forth between the
two personalities . Though she ultimately regains control , the incident leaves the Anna Marie persona wracked with guilt over what she did to Carol Danvers .
To defeat the Adversary , the X-Men's physical and spiritual essences are used as fuel for Forge 's energy star , which closes the doorway to the Adversary 's
plane of existence . Roma , a prisoner of the Adversary and guardian of the multiverse , recreates the fallen X-Men from scratch , making her own minor
alterations . Now invisible to cameras and all forms of detection equipment , the X-Men resettle to Australia , defeating the Reavers and claiming their base in
the Outback as a new base of operations . The X-Men use their new status to attack anti-mutant threats around the world . The island nation of Genosha 's super
powered agents , the Press Gang , capture Rogue and Wolverine , and Wipeout fully cancels their abilities . Rogue is then sexually molested by her guards .
</item 4>

<item 5>
Rogue (comics)
She is also depicted as suffering side - effects from the mass terrigenesis , requiring regular injections to stop herself becoming ill or dying . When various
Avengers are brainwashed into civilian lives in the community of Pleasant Hill -- a S.H.I.E.L.D. project to ' reprogram ' supervillains into regular civilians
using fragments of a Cosmic Cube that has since gained sentience -- Rogue 's new identity of Claire sees through the deception thanks to telepathic training
provided by Professor X , allowing her mind to plant various clues that lead her to the rest of the team . Later on , the Red Skull attempts to mount a new
attack on the team , but Deadpool is able to resist the telepathic attack long enough to get Magneto 's old helmet on Rogue so that she can resist the Skull 's
telepathy . Rogue subsequently takes the Skull to a new facility where Beast is able to extract the uniquely Xavier elements from the Skull 's brain , depriving
him of Xavier 's telepathy , while Rogue and Johnny Storm incinerate the brain . Powers and abilities ( edit ) This section relies too much on references to
primary sources .
</item 5>

<item 6>
Rogue (comics)
She also still possessed a `` fluid genome '' that enabled Sage to use her as a conduit through which to channel the mutant powers of the X-Treme X-Men team in
a fight against Bogan . Sunfire powers ( edit ) In the short - lived volume three of her self - entitield series ( 2004 -- 2005 ) , Rogue absorbed a large
portion of the mutant Sunfire 's solar - absorption based powers . In addition to her own natural mutant abilities Rogue could then project intense heat and
flame , envelop her body in a fiery aura , fly by focusing her power downwards in a tight stream to propel her like a rocket , focus her power inward to
increase her strength ( though not at her Ms. Marvel levels ) , exercise immunity to heat and radiation , and see the infra - red spectrum . Rogue was
eventually purged of these abilities when she came into contact with Hope Summers . Wonder Man powers ( edit ) Rogue currently possesses Wonder Man 's essence ,
including his powers and psyche . Her organic tissues have been permeated with ionic energy , granting her an array of superhuman abilities .
</item 6>

<item 7>
Rogue (comics)
Over time , Rogue 's own abilities returned , although exactly how and when was never revealed or discussed . However , she no longer possessed the abilities
she had absorbed from Ms. Marvel . Rogue and Gambit were both put on Havok 's team and participated in various missions . As described in her own miniseries ,
Rogue then traveled down south to save a young mutant girl from her powers . While there , she met Campbell St. Ange , a young man who was immune to Rogue 's
lethal touch . Also while there , Rogue forcibly absorbed knowledge from her Aunt Carrie that explained that Rogue 's mother had traveled to the Far Banks , a
dream - realm , to stop her father from getting there himself . Rogue encountered the incorporeal spirit of her mother therein , and absorbed her memories .
After the reunion , her mother 's trapped spirit could finally move on . Rogue subsequently went back to her Aunt Carrie and made amends with her .
</item 7>

<item 8>
Graph query row:
entity: Rogue
relationship: RELATED_TO
related: Carol Danvers
fact: Rogue permanently absorbed Carol Danvers's powers and psyche.
context: None
detail: None
relation: bumps into
role: None
</item 8>

<item 9>
Rogue (comics)
Her visual cue is often the white streak that runs through her hair . Contents ( hide ) 1 Publication history 2 Fictional character biography 2.1 Early life 2.2
Brotherhood of Evil Mutants 2.3 X-Men 2.4 Return 2.5 X-Treme X-Men team 2.6 Back to the X-Men 2.7 Blood of Apocalypse 2.8 Endangered Species : Rogue 's X-Men
2.9 Messiah Complex 2.10 Being cured 2.11 Utopia 2.12 Nation - X 2.13 Necrosha 2.14 Post-Siege 2.15 Second Coming 2.16 Post `` Age of X '' 2.17 Avengers vs.
X-Men 2.18 Uncanny Avengers 2.19 X-Men ( Volume 4 ) 2.20 AXIS and return to Uncanny Avengers 2.21 All - New , All - Different Marvel 3 Powers and abilities 3.1
Mutant powers 3.2 Fully developed mutant abilities 3.3 Ms.
</item 9>

<item 10>
Rogue (comics)
Marvel fought the transfer process , which Rogue attested to sometime after the incident occurred . Most often this process happens instantly when Rogue touches
someone , but certain extraordinarily powerful beings have proven resistant to Rogue 's power , and she may only share part of their memories and power , as was
the case when Rogue once attempted to absorb power from the alien Magus . However , in the process of doing so she gained an immunity to the Technarch transmode
virus . After coming into contact with the supervillain Pandemic , Rogue 's powers were upgraded for a brief time into an instant death touch . Using her
upgraded powers , Rogue absorbed the Hecatomb and the psyches within it , putting her into a coma . As Rogue is absorbing the total psyche of a person , there
is a risk of a personality overwhelming her and taking control of her body . It has also been shown that even though the memories she has absorbed eventually
fade when a psyche returns to its body , remnants , or `` echoes '' , of the personalities of victims whose memories she has absorbed remain buried in her
subconscious indefinitely , and while there is little to no risk of those personalities overwhelming her like the Ms.
</item 10>

<item 11>
Rogue (comics)
However , Xavier is adamant and convinces the X-Men to stay . The team meets up with Wolverine in Tokyo , where his betrothed , Mariko Yashida , greets Rogue
with greater warmth than she had received from her own teammates . This kindness later motivates Rogue to take a fatal laser blast in order to shield Mariko .
Feeling indebted to her for saving his fiancée , Wolverine offers to transfer his healing power to her in order to save her life . She refuses , arguing that it
might kill him , but this only serves to gain his trust , and Wolverine touches her to transfer his power anyway . Soon after , she gains the full trust of the
rest of the team by using her power on a severely injured Colossus , willingly leaving herself in the same rigid , melted form as he was to allow Healer to heal
his wounds . Overhearing a frantic message from Carol Danvers ' former lover Michael Rossi causes the Danvers persona to become active . Under Danvers ' control
, Rogue invades the S.H.I.E.L.D. Helicarrier to rescue Rossi .
</item 11>

<item 12>
Rogue (comics)
This ability was not always reliable , however , and would randomly and sporadically activate . When she possessed Carol Danvers ' psyche , her `` double ''
consciousness made her highly resistant to telepathic probes , even those of Charles Xavier , which was said to have been a byproduct of two minds existing in
one body and / or Carol Danvers ' Kree physiology . The Ms. Marvel psyche was eventually torn out of Rogue in a subsequent issue , and it was destroyed by
Magneto . X-Treme abilities ( edit ) During the Maximum Security miniseries , Rogue absorbed an injured Cadre K girl named Z'Cann . The girl held on longer than
necessary , using her mind control to boost the process and because of this ( perhaps because she had absorbed a fluid Skrull physiology ) Rogue mutated further
, gaining the ability to ' recall ' the powers of anyone she had ever absorbed before , though she could not control when or which of these powers surfaced .
For a short time Rogue also had a Skrull appearance , scanned as though she had Skrull DNA , and had their shapeshifting powers , but these soon faded and she
returned to her normal appearance .
</item 12>

<item 13>
Rogue (comics)
She battles the Avengers using her newly acquired powers . While at the Pentagon , she literally bumps into Carol Danvers , leading into a fight with Storm and
Wolverine of the X-Men . Though Rogue proves more than a match for them , the three of them escape the Pentagon . Later , with Mystique and Destiny , Rogue
attacks Angel and Dazzler , but is overpowered by Dazzler . Rogue develops a grudge against Dazzler for her controllable mutation and her relationship with
Angel of the X-Men . Rogue is defeated by Dazzler a few times before Dazzler is publicly revealed to be a mutant and goes into hiding . Sometime after this ,
Rogue , Mystique and Destiny encountered the half - human , half Dire Wraith entity called Hybrid , with whom the three formed an alliance with against the
Spaceknight , Rom . However , when Rogue seized an opportunity to use her power on him , she experienced both his loneliness and his nobility . This moment had
a profound effect on her and served as a crucial turning point in her life .
</item 13>

<item 14>
Rogue (comics)
Through meditation , Rogue learned how to suppress the random manifestations of most of these abilities , but found herself with a new ' default ' state for a
time , where she possessed Wolverine 's claws and healing factor , Cyclops ' optic blasts - requiring her to wear ruby quartz glasses - while also still
retaining her mutant and Ms. Marvel powers . Later , Sage used her own mutant abilities to ' jump - start ' Rogue 's power , giving her the control to manifest
any ability she had ever absorbed , whenever she wished to . It is generally accepted that after regaining her abilities after X-Treme X-Men , she has lost this
ability . Though Z'Cann was a telepath , Rogue never displayed this power ( though she did manifest telepathy , it was with the Phoenix energy form , so it was
most likely an echo of Jean Grey 's powers ) . Powerless ( edit ) For a time Rogue lost all of her powers , including her original mutant ones , after she was
fatally injured in a fight with the mysterious warrior Vargas . During this period , she displayed exceptional fighting skills and agility , though it was said
these were not superhuman in nature .
</item 14>

<item 15>
Rogue (comics)
Ms. Marvel powers ( edit ) As a young woman , Rogue permanently absorbed the superhuman powers and the psyche of Carol Danvers , the original Ms. Marvel . This
provided her with superhuman strength , stamina , durability , reflexes , speed and a 7th sense . She was able to repel bullets and fly at sub-sonic speeds ,
much like Ms. Marvel could . In addition , she possessed an amalgamated mutant human / Kree physiology that rendered her resistant to most toxins and poisons ,
with the added effect of making her virtually invulnerable . Rogue on the cover of Rogue vol 3 # 7 ( March 2005 ) ; art by Frank G. D'Armata , Scot Eaton , and
Don Hillsman Rogue also gained a precognitive `` seventh sense '' that enables her to predict an enemy 's move subconsciously during battle . She used this
ability to predict where Nightcrawler would teleport and from which direction Magus of the Technarchy would attack . This ability was not always reliable ,
however , and would randomly and sporadically activate .
</item 15>

<item 16>
Rogue (comics)
Having for the moment absorbed some of Ares ' power she easily dispatches a small group of H.A.M.M.E.R. agents with superhuman strength and proceeds to steal
their tank , along with Gambit and Danger , in order to find the rest of the students . Rogue finds Trance as her powers are flaring out of control creating
powerful uncontrollable bio-electric blasts . Rogue tries to help calm Trance and help her gain control when Ms. Marvel appears . After taking out Gambit and
Danger , Rogue and Ms. Marvel fight ; Rogue is losing until Trance regains control and jumps in to help Rogue . Trance learns that her astral form is able to
punch Ms. Marvel when they are both intangible . After Gambit stuns Ms. Marvel , they teleport back to base where Trance receives medical attention . Nation - X
( edit ) As Utopia has become a safe haven for mutants , the entire population had to be on high alert following an attack on the X-Men by Emplate , who feeds
on mutant bone marrow for sustenance .
</item 16>

<item 17>
Rogue (comics)
Powers and abilities ( edit ) This section relies too much on references to primary sources . Please improve this section by adding secondary or tertiary
sources . ( March 2015 ) ( Learn how and when to remove this template message ) This section describes a work or element of fiction in a primarily in - universe
style . Please help rewrite it to explain the fiction more clearly and provide non-fictional perspective . ( March 2015 ) ( Learn how and when to remove this
template message ) Due to the nature of her unique mutant powers , Rogue has had several different abilities over the decades . Mutant powers ( edit ) Cover art
of Rogue vol. 3 , # 3 ( September 2004 ) ; art by Rodolfo Migliari . Rogue possesses the mutant ability to absorb the psyche and abilities of another human
being ( or members of some sapient alien races ) through skin contact . Rogue can absorb the memories , knowledge , talents , personality and physical abilities
( whether superhuman or not ) of the person she touches , as well as occasionally duplicating in herself physical characteristics of her victim .
</item 17>

<item 18>
Rogue (comics)
Therefore , Rogue considers her powers to be a curse . For most of her life , she limited her physical contact with others , including her on - off love
interest , Gambit . However , after many years , Rogue finally gained full control over her mutant ability . Hailing from the fictional Caldecott County ,
Mississippi , Rogue is the X-Men's self - described southern belle . A runaway , she was adopted by Mystique of the Brotherhood of Evil Mutants and grew up as a
villain . After Rogue permanently absorbs Ms. Marvel 's psyche and Kree powers , she reforms and turns to the X-Men , fearing for her sanity . Rogue 's real
name and early history were not revealed until nearly 20 years after her introduction . Until the back story provided by Robert Rodi in the ongoing Rogue series
, which began in September 2004 , Rogue 's background was only hinted at . Her name was revealed as Anna Marie , although her surname is still unknown . She has
sometimes adopted the name Raven , which is the first name of her foster mother , Mystique .
</item 18>

<item 19>
Rogue (comics)
When Professor Xavier removes the blocks , her powers are allowed to develop normally . With this new control , Rogue demonstrates the ability to absorb and
collectively utilize all the powers of the New X-Men , in order to defeat a rogue Predator X , with no apparent harm to either them or herself . Her power also
affects aliens , such as when she was transferred to a planet in another dimension by Magik , and one of the aliens involuntarily touches her and she gains the
ability to communicate in their language , along with their knowledge . She later uses a more lethal version of her powers against the Avengers during her fight
with them , even making Falcon and She - Hulk immediately unconscious without any negative feedback on her physical self ( besides She - Hulk 's green skin )
but she can not control the minds of the ones she absorbs . She absorbs their powers and renders them unconscious for a long time . The new twist in Rogue 's
powers consists of prompting her victims of her skin - to - skin contact , for a consent on the process .
</item 19>

<item 20>
Rogue (comics)
Marvel personality could , they can occasionally make their presences known . Fully developed mutant abilities ( edit ) Following the conclusion of Messiah
Complex , Rogue 's slate was wiped clean . The mutant baby 's touch mysteriously erased all of the previous memories and abilities Rogue had absorbed ,
including those of the Hecatomb . It also cured her of the Strain 88 virus . Rogue 's touch now simply steals the memories and abilities of individuals with
whom she comes in direct skin - to - skin contact . The longer the contact , the longer Rogue retains the absorbed information , powers , and also the abilities
of the individuals she absorbs . She can now control her powers , making her touch lethal -- or non-lethal -- at will . Following the events of X-Men : Legacy ,
Rogue appears to be able to activate her powers at will , as opposed to them being constantly active , as demonstrated when she kisses Gambit without incident .
Her inability to control her powers stemmed from mental blocks within her mind which formed each time she used her abilities , crippling the development of her
powers from their nascent stage . When Professor Xavier removes the blocks , her powers are allowed to develop normally .
</item 20>
=== END ITEM id=d587363d7c52f315 ===

=== ITEM id=21a8280d8c9c36ad ===
Gold sentences and facts:
Sentence 0: Corn Ranch is a spaceport in the West Texas town of Van Horn, Texas, where flight tests of the New Shepard are carried out by Blue Origin.
  Fact 0.0: Corn Ranch is a spaceport.
  Fact 0.1: Corn Ranch is located in the West Texas town of Van Horn, Texas.
  Fact 0.2: Flight tests of the New Shepard are carried out at Corn Ranch.
  Fact 0.3: Flight tests of the New Shepard are carried out by Blue Origin.
Sentence 1: Blue Origin is an American privately funded aerospace manufacturer and spaceflight services company set up by Amazon.com founder Jeff Bezos with its headquarters in Kent, Washington.
  Fact 1.0: Blue Origin is an American privately funded aerospace manufacturer.
  Fact 1.1: Blue Origin is a spaceflight services company.
  Fact 1.2: Blue Origin was set up by Amazon.com founder Jeff Bezos.
  Fact 1.3: Blue Origin has its headquarters in Kent, Washington.

Retrieved items:
<item 1>
Tonopah Test Range
Tonopah Test Range (TTR), is a restricted military installation located about 30 mi southeast of Tonopah, Nevada.

 It is part of the northern fringe of the Nellis Range, measuring 625 sqmi .

 Tonopah Test Range is located about 70 mi northwest of Groom Dry Lake, the home of the Area 51 facility.

 Like the Groom Lake facility, Tonopah is a site of interest to conspiracy theorists, mostly for its use of experimental and classified aircraft.

 As such, it is not the focus of alien enthusiasts, unlike its neighbor.

 It is currently used for nuclear weapons stockpile reliability testing, research and development of fusing and firing systems, and testing nuclear weapon
delivery systems.

 The airspace comprises restricted area R-4809 of the Nevada Test and Training Range and is often used for military training.
</item 1>

<item 2>
Blue Origin
Blue Origin is an American privately funded aerospace manufacturer and spaceflight services company set up by Amazon.com founder Jeff Bezos with its
headquarters in Kent, Washington.

 The company is developing technologies to enable private human access to space with the goal to dramatically lower costs and increase reliability.

 Blue Origin is employing an incremental approach from suborbital to orbital flight, with each developmental step building on its prior work.

 The company motto is ""Gradatim Ferociter"", Latin for "Step by Step, Ferociously".

 Blue Origin is developing a variety of technologies, with a focus on rocket-powered Vertical Takeoff and Vertical Landing (VTVL) vehicles for access to
suborbital and orbital space.

 The company's name refers to the blue planet, Earth, as the point of origin.
</item 2>

<item 3>
Rick Husband Amarillo International Airport
Rick Husband Amarillo International Airport (IATA: AMA, ICAO: KAMA, FAA LID: AMA) is a public airport six miles (10 km) east of downtown Amarillo, in Potter and
Randall Counties, Texas, United States.

 The airport was renamed in 2003 after NASA astronaut and Amarillo native Rick Husband, who died in the Space Shuttle "Columbia" disaster in February of that
year.
</item 3>

<item 4>
Northern California TRACON
Northern California TRACON (NCT) (Terminal Radar Approach Control), or NorCal TRACON for short, is an air traffic control facility that provides safety alerts,
separation, and sequencing of air traffic arriving, departing, and transiting the airspace and airports in Northern California.

 Located in Rancho Cordova near Sacramento, NCT controls airspace over 19000 square miles, and serves Reno International Airport, Sacramento International
Airport, San Jose International Airport, Oakland International Airport, and San Francisco International Airport, plus 19 other smaller airports with air traffic
control towers.

 NCT is the 3rd busiest TRACON in America.

 NorCal TRACON is the step between local control (in an airport's control tower) and Air Route Traffic Control Center (ARTCC), in this case, Oakland Center
(ICAO code: ZOA).

 San Francisco International Airport is the 2nd largest airport in California and the largest airport serving Northern California.
</item 4>

<item 5>
RAAF Base Amberley
Amberley was one of only two airfields in Australia (the other being Darwin International Airport) that were listed as a Transoceanic Abort (TOA) landing site
for the Space Shuttle.

 Amberley is currently undergoing a A$64 million dollar re-development program.

 The RAAF has plans to have Amberley operating as its "superbase" with flights of F/A-18F Super Hornets, F-35 Lightning II, KC-30A, C-17 Globemaster.

 No. 35 Squadron (Operating C-27J Spartan) is planned to move to the base from RAAF Base Richmond after it is fully equipped with the C-27J.
</item 5>

<item 6>
John D. Odegard School of Aerospace Sciences
The John D. Odegard School of Aerospace Sciences (UND Aerospace) is a multidisciplinary college within the University of North Dakota (UND) in Grand Forks,
North Dakota.

 The school was formed in 1968.

 The majority of the school's fleet of over 120 aircraft is based at nearby Grand Forks International Airport and is the largest fleet of civilian flight
training aircraft in North America.

 UND Aerospace also operates flight training centers in Crookston, Minnesota, and Phoenix, Arizona.

 Today, the school has many aerospace-related programs including commercial aviation (fixed wing and rotorcraft), air traffic control, airport management, Space
Studies, Computer Science, Atmospheric Sciences, and Earth System Science & Policy.

 Currently, the school has over 500 faculty and 1,900 students making it the second largest of UND’s degree-granting colleges.

 The present dean of the school is Dr. Paul Lindseth.
</item 6>

<item 7>
GoJet Airlines
GoJet Airlines LLC is a company headquartered in Bridgeton, Missouri, United States.

 Wholly owned by Trans States Holdings, it has 1670 employees.

 It operates commuter feeder services under the United Express and Delta Connection names.

 Go Jet Airlines has crew bases at Lambert-Saint Louis International Airport, O'Hare International Airport, Denver International Airport, and Raleigh-Durham
International Airport.

 Flights are currently operated out of United's hubs at O'Hare International Airport and Denver International Airport, as well as Lambert-Saint Louis
International Airport.

 GoJet's Delta Connection flights currently operate out of Lambert-Saint Louis International Airport , Detroit Metropolitan Airport and Raleigh-Durham
International Airport.

 Its call sign "Lindbergh" is named after aviation pioneer Charles Lindbergh, who flew the "Spirit of St. Louis" solo across the Atlantic Ocean in 1927, the
first person to do so.
</item 7>

<item 8>
H-T Ranch
H-T Ranch is a historic ranch complex 10 mi west of Amidon, North Dakota.

 The ranch originally consisted of ten buildings; however, only the ranch house and log barn survive.

 The ranch served as the headquarters of the Little Missouri Cattle Company, which was run by Arthur Clark Hidekoper.

 Hidekober established the ranch in the 1880s, and by the end of the decade, it had become the "most notable" ranch in the area.

 The ranch house, called Shackford, was built in 1896; its uncommon style resembles a bungalow but also borrows from other styles such as the Stick style.

 By 1906, the "Fargo Forum" described the ranch as "the biggest and most important [ranch] in the state" and "one of the largest horse raising outlets in the
world".

 In the same year, Hidekoper sold the 70,000 acre ranch; the sale was the largest land deal in North Dakota history.

 After the sale, a land company reduced the ranch to 5000 acre ; it was later used as a dude ranch in the 1920s.
</item 8>

<item 9>
Preston, Wharton County, Texas
Preston is a ghost town in Wharton County in the U.S. state of Texas.

 The one-time settlement was located in the land grant belonging to Old Three Hundred settler John Huff near an important north-south trail.

 During the early years of the Republic of Texas lots were sold and a town took shape.

 Postal service began in 1839 and ceased in 1857.

 The only evidence that a town existed is an old cemetery near Farm to Market Road 1096 (FM 1096) south of Iago.
</item 9>

<item 10>
Sacramento Republic FC
Sacramento Republic FC is an American professional soccer team based in Sacramento, California.

 It plays in the Western Conference of the United Soccer League.

 Co-founded by Warren Smith and Joe Wagoner in 2012, the team started play in 2014 at Hughes Stadium, a 20,231 seat stadium.

 They moved mid-season to their current home at Papa Murphy's Park.

 Since then, Republic FC won the 2014 USL championship and made the playoffs three times.

 With fan support and attendance, the team prepared an expansion bid for Major League Soccer, which was submitted in January 2017.

 On May 15, 2017, MLS bid proponent Sac Soccer & Entertainment Holdings, led by Kevin Nagle, officially acquired Sacramento Republic FC from President and
Co-Founder Warren Smith.

 The team is working with the city of Sacramento to build a $226 million stadium in the large Railyards urban infill project.
</item 10>

<item 11>
M7 Aerospace
M7 Aerospace LP is an aerospace company with its headquarters on the property of San Antonio International Airport in Uptown San Antonio, Texas, United States.
</item 11>

<item 12>
KKBN
KKBN (93.5 FM) The Cabin a radio station since 1986 broadcasting a Country music format since March 2000.

 Licensed to Twain Harte, California, United States, the station serves the greater Mother Lode area comprising Tuolumne and Calaveras Counties with a combined
population of approximately 110,000.

 The station is currently owned by Clarke Broadcasting Corporation.
</item 12>

<item 13>
Texas Air &amp; Space Museum
The Texas Air & Space Museum is an aviation museum located near Rick Husband Amarillo International Airport in Amarillo, Texas.

 The museum displays civilian and military aircraft as well as a wide range of air and space artifacts.
</item 13>

<item 14>
Groom Lake (salt flat)
Groom Lake is a salt flat in Nevada used for runways of the Nellis Bombing Range Test Site airport (KXTA).

 It is located immediately north of the Area 51 USAF installation.

 The lake at 4409 ft elevation is approximately 3.7 mi from north to south and 3 mi from east to west at its widest point, and is approximately 11.3 miles in
circumference.

 Located within the namesake Groom Lake Valley portion of the Tonopah Basin, the lake is 25 mi south of Rachel, Nevada.
</item 14>

<item 15>
Rachel, Nevada
Rachel is a census-designated place (CDP) in Lincoln County, Nevada, United States.

 As of the 2010 census it had a population of 54.

 As the closest habitation to the Nellis Air Force Range and Area 51, Rachel enjoys a modest celebrity, particularly among aviation enthusiasts and UFO hunters.

 North of the town is the Quinn Canyon Range, which has the ghost town of Adaven.
</item 15>

<item 16>
SyberJet Aircraft
SyberJet Aircraft is the manufacturer of the SJ30 light business jet.

 The company's headquarters is in Cedar City, Utah adjacent to the Cedar City Regional Airport with additional engineering offices and manufacturing, service,
repair and fatigue test facilities near and on the San Antonio International Airport in San Antonio, Texas.
</item 16>

<item 17>
NASA Research and Engineering Network
The NASA Research and Engineering Network (NREN) is a nationwide Wide Area Network which connects selected NASA centers and peers with other high-performance
network test-beds.

 It enables NASA scientists, engineers, and researchers to reach their partners within other federal agencies and academia.
</item 17>

<item 18>
LSO (company)
LSO, formerly Lone Star Overnight, is a regional shipping carrier that focuses on overnight delivery, utilizing both air and ground transportation, to every
address in Texas, southeastern New Mexico and all major metro markets in Oklahoma, Louisiana, Arkansas, Alabama & Tennessee, plus the country of Mexico.

 Headquartered in Austin, Texas, LSO offers hundreds of drop box locations throughout its service area.

 Like its competitors, LSO’s brand distinguishes itself with a signature shade of blue.
</item 18>

<item 19>
Grand Sky
Grand Sky is an UAS (unmanned aerial systems)-specific business and aviation park located at Grand Forks Air Force Base near Grand Forks, North Dakota.

 A groundbreaking for the development was held in September 2015, making it the first UAS business and aviation park in the U.S.

 The park consists of 217 acres and includes access to the Grand Forks Air Force Base runway for large UAS flights.
</item 19>

<item 20>
Corn Ranch
Corn Ranch is a spaceport in the West Texas town of Van Horn, Texas, where flight tests of the New Shepard are carried out by Blue Origin.

 The 165,000-acre (670 km²) land parcel was purchased by Internet billionaire Jeff Bezos.

 The first flight test took place on November 13, 2006 with the goal of providing commercial tourist flights.
</item 20>
=== END ITEM id=21a8280d8c9c36ad ===

=== ITEM id=3cf99340fea9f77b ===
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
Retrieved 14 April 2016 . Jump up ^ `` Autobahn speed limits : Germany 's love of the fast lane '' . BBC News . Retrieved 14 April 2016 . Jump up ^ `` Vorerst
kein generelles Tempolimit auf Autobahnen ( For Now , No General Speed Limit on Autobahns ) '' . Stuttgarter Zeitung. 2011 - 08 - 20 . Retrieved 2014 - 04 - 07
. Die grün - rote Landesregierung plant kein generelles Tempolimit auf den Autobahnen .
</item 1>

<item 2>
Autobahn
In 2006 , speeds were recorded using automated detection loops in the State of Brandenburg at two points : on a six - lane section of A9 near Niemegk with a 130
km / h ( 81 mph ) advisory speed limit ; and on a four - lane section of A10 bypassing Berlin near Groß Kreutz with a 120 km / h ( 75 mph ) mandatory limit .
</item 2>

<item 3>
Autobahn
After the world wars ( edit ) In December 1952 the West German legislature voted to abolish all national speed limits , seeing them as Nazi relics , reverting
to State - level decisions . National limits were reestablished incrementally . The 50 km / h ( 31 mph ) urban limit was enacted in 1956 , effective in 1957 .
The 100 km / h ( 62 mph ) limit on rural roads -- except autobahns -- became effective in 1972 . Oil crisis of the 1970s ( edit ) Just prior to the 1973 oil
crisis , Germany , Switzerland , and Austria all had no general speed restriction on autobahns . During the crisis , like other nations , Germany imposed
temporary speed restrictions ; for example , 100 km / h ( 62 mph ) on autobahns effective November 13 , 1973 . Automakers projected a 20 % plunge in sales ,
which they attributed in part to the lowered speed limits . The 100 km / h limit championed by Transportation Minister Lauritz Lauritzen lasted 111 days .
</item 3>

<item 4>
Autobahn
However , Baden - Württemberg is an important location for the German motor industry , including the headquarters of Daimler AG and Porsche ; the ruling
coalition ultimately decided against a state - level limit on its 675 kilometres ( 419 mi ) of speed - unlimited roads -- arguing for nationwide speed limit
instead . In 2014 , the conservative - liberal ruling coalition of Saxony confirmed its rejection of a general speed limit on autobahns , instead advocating
dynamic traffic controls where appropriate . Between 2010 and 2014 in the State of Hesse , transportation ministers Dieter Posch and his successor Florian
Rentsch , both members of the Free Democratic Party , removed or raised speed limits on several sections of autobahn following regular 5 - year reviews of speed
limit effectiveness ; some sections just prior to the installation of Tarek Al - Wazir ( Green Party ) as Transportation Minister in January 2014 as part of an
uneasy CDU - green coalition government .
</item 4>

<item 5>
Autobahn
Adjacent nations with unlimited speed autobahns , Austria and Switzerland , imposed permanent 130 km / h ( 81 mph ) limits after the crisis . However , after
the crisis eased in 1974 , the upper house of the German parliament , which was controlled by conservative parties , successfully resisted the imposition of a
permanent mandatory limit supported by Chancellor Brandt . The upper house insisted on a 130 km / h ( 81 mph ) recommended limit until a thorough study of the
effects of a mandatory limit could be conducted . Accordingly , the Federal Highway Research Institute conducted a multiple - year experiment , switching
between mandatory and recommended limits on two test stretches of autobahn . In the final report issued in 1977 , the Institute stated the mandatory speed limit
could reduce the autobahn death toll but there would be economic impacts , so a political decision had to be made due to the trade - offs involved . At that
time , the Federal Government declined to impose a mandatory limit . The fatality rate trend on the German autobahn mirrored those of other nations ' motorways
that imposed a general speed limit .
</item 5>

<item 6>
Autobahn
Truck stop Scandinavian Park off the A 7 Rest area Dammer Berge on the A 1 Rest areas and truck stops are marked several times , starting several kilometres in
advance , and with larger signs that often include icons announcing what kinds of facilities travellers can expect . Speed limits ( edit ) Autobahn with three
separate lanes in each direction and an emergency lane On the autobahns there is an advisory speed limit ( Richtgeschwindigkeit ) of 130 km / h ( unless
otherwise regulated by signs ) . The `` limits no longer apply '' ( Ende aller Streckenverbote ) sign , indicating a return to the default speed , while lifting
all other limits as well ( all limits are indicated by round signs with red border ) . GPS tracks colored according to speed show considerable speed differences
at an autobahn crossing Germany 's autobahns are famous for being among the few public roads in the world without blanket speed limits for cars and motorcycles
. As such , they are important German cultural identifiers , `` ... often mentioned in hushed , reverential tones by motoring enthusiasts and looked at with a
mix of awe and terror by outsiders . '' Some speed limits are implemented on different autobahns .
</item 6>

<item 7>
Autobahn
Certain stretches have lower speed limits during wet weather . Some areas have a speed limit of 120 km / h ( 75 mph ) in order to reduce noise pollution during
overnight hours ( usually 10pm -- 6am ) or because of increased traffic during daytime ( 6am -- 8pm ) . Dynamic traffic signs on an Autobahn Some limits were
imposed to reduce pollution and noise . Limits can also be temporarily put into place through dynamic traffic guidance systems that display the according
message . More than half of the total length of the German autobahn network has no speed limit , about one third has a permanent limit , and the remaining parts
have a temporary or conditional limit . Some cars with very powerful engines can reach speeds of well over 300 km / h ( 190 mph ) . Major German car
manufacturers , except Porsche , follow a gentlemen 's agreement by electronically limiting the top speeds of their cars -- with the exception of some top of
the range models or engines -- to 250 km / h ( 155 mph ) .
</item 7>

<item 8>
Speed limit
This speed zone is scheduled to be activated November 2016 . Roads without speed limits ( edit ) German border crossing sign showing 50 km / h ( 31 mph ) limit
in built - up areas , 100 km / h ( 62 mph ) in rural areas , but a legal advisory 130 km / h ( 81 mph ) limit for the Autobahn ( motorway ) , increasing
liability in the case of an accident from driving faster Just over half of the German autobahns have only an advisory speed limit ( called in German
Richtgeschwindigkeit ) , 15 % have temporary speed limits due to weather or traffic conditions and 33 % have permanent speed limits , according to 2008
estimates . German federal highways and any road outside of towns which is either a dual carriageway or features at least two lanes per direction do have a
general speed limit of 100 km / h . Usually it is reduced to 80 km / h at Allée - streets ( federal highways bordered by trees or bushes on one or both sites )
.
</item 8>

<item 9>
Hesse Green leader and Transport Minister Tarek Al-Wazir predicted Germany would eventually adopt an autobahn speed limit, comparing resistance to America’s
gun-rights debate and likening the change to restaurant smoking bans. Germany’s first national limit was imposed in 1939 at 80 km/h; after the war, the Nazi
limits initially continued. Later rules included a 130 km/h autobahn advisory limit and 100 km/h on rural roads. Hesse briefly tested lower limits in 199
</item 9>

<item 10>
From 2006 to 2008, German autobahn length grew 505 km to 25,240 km. The share with permanent or conditional limits rose from 26.7% to 30.4%; advisory-only
sections fell from 69.2% to 65.5%. Limits are generally 100–130 km/h, with roadworks typically 80 km/h. Historical data show rising light-vehicle speeds and
more drivers exceeding 130 km/h. On free-flowing
</item 10>

<item 11>
Germany’s autobahn network spans about 13,000 km; routes use blue signs, and 130 km/h is advisory where no posted limit applies. More than half the network is
often unrestricted, though temporary and permanent limits are common. Speed-limit debate has persisted since postwar limits were abolished in 1952, with only
brief national restrictions; states favor targeted controls or federal action. Autobahns have relatively low fatality rates per distance but severe crashes and
high speeds fuel safety and environmental
</item 11>

<item 12>
In December 1952, West Germany abolished national speed limits, viewing them as Nazi relics and leaving decisions to the states. Limits returned gradually: 50
km/h in urban areas from 1957 and 100 km/h on non-autobahn rural roads from 1972. Before the 1973 oil crisis, Germany, Switzerland, and Austria had no general
autobahn speed limits. Germany temporarily imposed a 100 km/h autobahn limit from November 13, 1973; it
</item 12>

<item 13>
Autobahn
These limiters can be deactivated , so speeds up to 300 km / h ( 190 mph ) might arise on the German autobahn , but due to other traffic , such speeds are
generally not attainable except during certain times like between 10 p.m. and 6 a.m. or on Sundays ( when trucks drivers have to rest by law ) . Furthermore ,
there are certain autobahn sections which are known for having light traffic , making such speeds attainable during most days ( especially some of those located
in Eastern Germany ) . Most unlimited sections of the autobahn are located outside densely populated areas . Vehicles with a top speed less than 60 km / h ( 37
mph ) ( such as quads , low - end microcars , and agricultural / construction equipment ) are not allowed to use the autobahn , nor are motorcycles and scooters
with low engine capacity regardless of top speed ( mainly applicable to mopeds which are typically limited to 25 or 45 km / h anyway ) . To comply with this
limit , heavy - duty trucks in Germany ( e.g. mobile cranes , tank transporters etc . )
</item 13>

<item 14>
Autobahn
The Federal Road Research Institute ( Bundesanstalt für Straßenwesen ) solicited information about speed regulations on autobahns from the sixteen States and
reported the following , comparing the years 2006 and 2008 : Parameter 2006 2008 Change Autobahn Carriageway - Km 24,735 km 25,240 km + 505 km Advisory Limit
Only 69.2 % 65.5 % - 580 km Variable Limit ( with Advisory Maximum ) 4.2 % 4.1 % - 5 km Permanent or Conditional Speed Limit 26.7 % 30.4 % + 1,090 km Except at
construction sites , the general speed limits , where they apply , are usually between 100 km / h ( 62 mph ) and 130 km / h ( 81 mph ) ; construction sites
usually have a speed limit of 80 km / h ( 50 mph ) but the limit may be as low as 60 km / h ( 37 mph ) . In rare cases , sections may have limits of 40 km / h (
25 mph ) , or on one ramp 30 km / h ( 19 mph ) .
</item 14>

<item 15>
Autobahn
Nearly all exits are to the right . The earliest motorways were flanked by shoulders about 60 centimetres ( 24 in ) in width , constructed of varying materials
; right - hand shoulders on many autobahns were later retrofitted to 120 centimetres ( 47 in ) in width when it was realized cars needed the additional space to
pull off the autobahn safely . In the postwar years , a thicker asphaltic concrete cross-section with full paved hard shoulders came into general use . The top
design speed was approximately 160 km / h ( 99 mph ) in flat country but lower design speeds were used in hilly or mountainous terrain . A flat - country
autobahn that was constructed to meet standards during the Nazi period , could support the speed of up to 150 km / h ( 93 mph ) on curves . The current autobahn
numbering system in use in Germany was introduced in 1974 . All autobahns are named by using the capital letter A , which simply stands for `` Autobahn ''
followed by a blank and a number ( for example A 8 ) . The main autobahns going all across Germany have a single digit number .
</item 15>

<item 16>
Autobahn
mobile cranes , tank transporters etc . ) often have a maximum design speed of 62 km / h ( 39 mph ) ( usually denoted by a round black - on - white sign with ``
62 '' on it ) , along with flashing orange beacons to warn approaching cars that they are travelling slowly . There is no general minimum speed but drivers are
not allowed to drive at an unnecessarily low speed as this would lead to significant traffic disturbance and an increased collision risk . Public debate ( edit
) German national speed limits have a historical association with war - time restrictions and deprivations , the Nazi era , and the Soviet era in East Germany .
`` Free driving for free citizens '' ( `` freie Fahrt für freie Bürger '' ) , a slogan promoted by the German Auto Club since the 1970s , is a popular slogan
among those opposing autobahn speed restrictions .
</item 16>

<item 17>
Autobahn speed limits vary: over half the network is unrestricted, about a third has permanent limits, and the rest has temporary or conditional limits, often
for wet weather, noise, pollution, or traffic. Dynamic signs can impose temporary restrictions. Many German automakers electronically limit most models to 250
km/h, though this can be disabled; higher speeds are possible but usually limited by traffic. Vehicles unable to reach 60 km/h, including low-powered mopeds,
are barred. Slow heavy vehicles
</item 17>

<item 18>
German autobahn rest areas and truck stops are signposted several kilometres ahead, often with icons showing available facilities. Many stretches have no
general speed limit, making the autobahn distinctive, but posted limits apply at many ramps, interchanges, hazards, and roadworks. The default advisory speed
(Richtgeschwindigkeit) is 130 km/h; it is not enforceable, but speeding above it may increase a driver’s share of liability after a crash. Vehicle-specific
limits include 60 km/h
</item 18>

<item 19>
Autobahn
The official German term is Bundesautobahn ( plural Bundesautobahnen , abbreviated BAB ) , which translates as `` federal motorway '' . The literal meaning of
the word Bundesautobahn is `` Federal Auto ( mobile ) Track '' . German autobahns have no federally mandated speed limit for some classes of vehicles . However
, limits are posted ( and enforced ) in areas that are urbanized , substandard , accident - prone , or under construction . On speed - unrestricted stretches ,
an advisory speed limit ( Richtgeschwindigkeit ) of 130 kilometres per hour ( 81 mph ) applies . While going faster is not illegal as such in the absence of a
speed limit , it can cause an increased liability in the case of an accident ; courts have ruled that an `` ideal driver '' who is exempt from absolute
liability for `` inevitable '' tort under the law would not exceed Richtgeschwindigkeit . A 2008 estimate reported that 52 % of the autobahn network had only
the advisory speed limit , 15 % had temporary speed limits due to weather or traffic conditions , and 33 % had permanent speed limits .
</item 19>

<item 20>
The excerpt is mainly a bibliography on Germany’s Autobahn: its history, safety, environmental effects, and long-running debate over speed limits. Germany is
noted for having no general motorway speed limit, though many sections have local limits; one cited estimate says 65% were unrestricted and 35% limited to 120
km/h. A general 100 km/h limit lasted only 111 days in 1973–74. Sources also challenge myths about Hitler’s role in building the Autob
</item 20>
=== END ITEM id=3cf99340fea9f77b ===
