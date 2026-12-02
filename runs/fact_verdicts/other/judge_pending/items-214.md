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

This file has 5 items.

=== ITEM id=16b6b751bae71942 ===
Gold sentences and facts:
Sentence 0: `` Fore ! '' , originally an Australian interjection , is used to warn anyone standing or moving in the flight of a golf ball . The mention of the term in an 1881 Australian Golf Museum indicates that the term was in use at least as early as that period .
  Fact 0.0: Fore is originally an Australian interjection.
  Fact 0.1: Fore is used to warn anyone standing or moving in the flight of a golf ball.
  Fact 0.2: An 1881 Australian Golf Museum mention of the term exists.
  Fact 0.3: The 1881 mention indicates that the term Fore was in use at least as early as 1881.

Retrieved items:
<item 1>
Forensic firearm examination
Forensic firearm examination - wikipedia Forensic firearm examination Jump to : navigation , search Part of a series on Forensic science Physiological ( show )
Anthropology Biology Bloodstain pattern analysis Botany Dentistry DNA phenotyping DNA profiling Entomology Epidemiology Medicine Palynology Pathology Podiatry
Toxicology Social ( show ) Psychiatry Psychology Psychotherapy Social work Criminalistics ( hide ) Accounting Body identification Chemistry Facial
reconstruction Fingerprint analysis Firearm examination Footwear evidence Forensic arts Profiling Gloveprint analysis Palmprint analysis Questioned document
examination Vein matching Digital forensics ( show ) Computer exams Data analysis Database study Mobile devices Network analysis Photography Video analysis
Audio analysis Related disciplines ( show ) Electrical engineering Engineering Fire investigation Fire accelerant detection Fractography Linguistics Materials
engineering Polymer engineering Statistics Traffic collision reconstruction Related articles ( show ) Crime scene CSI effect Perry Mason syndrome Pollen
calendar Skid mark Trace evidence Use of DNA in forensic entomology Outline Forensic firearm examination is the forensic process of examining the
characteristics of firearms as well as any cartridges or bullets left behind at a crime scene . Specialists in this field are tasked with linking bullets and
cartridges to weapons and weapons to individuals .
</item 1>

<item 2>
Fore (golf)
You can help Wikipedia by expanding it . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Fore_(golf)&oldid=802796028 '' Categories : Golf
terminology Scottish English Golf stubs Hidden categories : All articles with specifically marked weasel - worded phrases Articles with specifically marked
weasel - worded phrases from January 2016 All stub articles Talk About Wikipedia Hrvatski Italiano Norsk Srpskohrvatski / српскохрватски Svenska Edit links This
page was last edited on 28 September 2017 , at 14 : 56 . About Wikipedia
</item 2>

<item 3>
Pencil
Consequently , it was called plumbago ( Latin for `` lead ore '' ) . Because the pencil core is still referred to as `` lead '' , or a `` lead '' , many people
have the misconception that the graphite in the pencil is lead , and the black core of pencils is still referred to as lead , even though it never contained the
element lead . The words for pencil in German ( bleistift ) , Irish ( peann luaidhe ) , Arabic ( قلم رصاص qalam raṣāṣ ) , and some other languages literally
mean lead pen . The value of graphite would soon be realised to be enormous , mainly because it could be used to line the moulds for cannonballs ; the mines
were taken over by the Crown and were guarded . When sufficient stores of graphite had been accumulated , the mines were flooded to prevent theft until more was
required . The usefulness of graphite for pencils was discovered as well , but graphite for pencils had to be smuggled . The news of the usefulness of these
early pencils spread far and wide , attracting the attention of artists all over the known world . Because graphite is soft , it requires some form of
encasement .
</item 3>

<item 4>
Fore (golf)
Fore ( golf ) - Wikipedia Fore ( golf ) Jump to : navigation , search The tough rubber core of a golf ball makes it a hazard to others following a wayward shot
, despite its weight not exceeding 45.93 g ( 1.62 oz ) `` Fore ! '' , originally an Australian interjection , is used to warn anyone standing or moving in the
flight of a golf ball . The mention of the term in an 1881 Australian Golf Museum indicates that the term was in use at least as early as that period . It is
believed to come from the military `` beware before '' , which an artilleryman about to fire would yell alerting nearby infantrymen to drop to the ground to
avoid the shells overhead . ( Before may mean `` in front of ( the gun being fired ) '' ; fore may mean `` ( look ) ahead '' . ) Other possible origins include
the term being derived from the term `` fore - caddie '' , a caddie waiting down range from the golfer to find where the ball lands .
</item 4>

<item 5>
Orc (Middle-earth)
The original edition of The Hobbit and early drafts of The Lord of the Rings first used goblin everywhere and used hobgoblin for larger , more evil goblins .
While investigating possible sources for the word `` Hobbit '' , Tolkien realised he had made a mistake in using hob - , which is traditionally used to mean a
smaller entity , not a larger one . In later writings , after The Lord of the Rings , ( including The Adventures of Tom Bombadil and many essays published in
The Peoples of Middle - earth ) , Tolkien preferred the spelling Ork , evidently mainly to avoid the form Orcish , which would be naturally pronounced with the
c as / s / instead of / k / in English . Tolkien indeed used the adjective Orkish . According to George MacDonald Fraser in The Light 's on at Signpost ,
Tolkien answered a letter on this subject , confirming that Orcs and goblins were indeed identical . Physical appearance ( edit ) Orcs are described as ugly and
filthy fanged humanoids .
</item 5>

<item 6>
Forensic firearm examination
Class characteristics ( edit ) Preliminary examination of the bullet can exclude a large number of weapons by examining the general characteristics of a
recovered bullet . By determining general aspects of the fired ammunition , a number of weapons can be immediately excluded as being incapable of firing that
type of bullet . The make and model of the weapon can also be inferred from the combination of different class characteristics that are common to specific
manufactures . The three main class characteristics of all bullets are the lands and grooves , the caliber of the bullet , and the rifling twist . All three can
be tied directly to the type of barrel that was used to fire the bullet . The lands and grooves of barrel are the bumps and valleys created when the rifling is
created . The caliber is the diameter of the barrel . The twist is the direction of the striations left by the barrel 's rifling , clockwise ( right - handed )
or counterclockwise ( left - handed ) . Most barrels will have a right - handed twist with the exception of weapons created by the Colt 's Manufacturing Company
which uses left - handed twists .
</item 6>

<item 7>
Fore (golf)
These caddies were often warned about oncoming golf balls by a shout of the term `` fore - caddie '' which was eventually shortened to just `` fore ! '' . The
Colonel Bogey March is based on the descending minor third which the original Colonel Bogey whistled instead of yelling Fore around 1914 . Notes ( edit ) Jump
up ^ SND : Fore ^ Jump up to : Why Do Golfers Yell `` Fore '' for Errant Shots ? retrieved June 15 , 2007 Jump up ^ Derivation 4 Fore ! and Caddie retrieved
June 15 , 2007 Jump up ^ The Windsor Magazine : An Illustrated Monthly for Men and Women Vol. 33 , no . 192 ( December 1910 ) References ( edit ) Scott , James
Sibbald David , The British Army : Its Origin , Progress , and Equipment , 1868 Windsor Magazine : An Illustrated Monthly for Men and Women Vol. 32 , no . 292 (
December 1910 ) This golf - related article is a stub . You can help Wikipedia by expanding it .
</item 7>

<item 8>
Forensic firearm examination
1 Magnetic particle inspection 2.2. 2 Chemical restoration 3 Examination of cartridges 4 Examination of bullets 4.1 Class characteristics 4.2 Individual
characteristics 5 Striation databasing 6 Criticisms 7 See also 8 References History ( edit ) The ability to compare ammunition is a direct result of the
invention of rifling around the turn of the 16th century . By forcing the bullet to spin as it travels down the barrel of the weapon the bullet 's accuracy
greatly increases . At the same time , the rifling leaves marks on the bullet that are indicative of that particular barrel . Prior to mass production of
firearms , each barrel and bullet mold was hand made by gunsmiths making them unique . The first successful documented case of forensic firearm examination
occurred in 1835 when a member of the Bow Street Runners in London matched a recovered bullet from a murder victim to a specific mold in a suspect 's home
confirming that he made the bullet . Further evidence that the bullet maker was the perpetrator was found in his home and he was convicted .
</item 8>

<item 9>
Orc (Middle-earth)
Christopher Tolkien notes that while the author clearly differentiates between `` goblins and Orcs '' in the Tale of Tinúviel , the two terms appear to be
synonymous in the Tale of Turambar . The word Gongs is also used on a few occasions ; it appears both distinct from Orcs and as a sub-type of Orc . Christopher
Tolkien remarks that Gongs are `` evil beings obscurely related to Orcs '' . Both goblins and Orcs are occasionally mentioned as being `` of Melkor '' and also
acting independently . Orcs , goblins , and gongs appear in Tolkien 's two lexicons of elvish languages . The Qenya Lexicon from approximately 1915 defines Orc
as meaning `` monster , demon '' , and the Gnomish Lexicon dated 1917 defines Orc as `` goblin '' and Gong as `` one of a tribe of the Orcs , a goblin '' .
Christopher Tolkien also notes that in the latter lexicon , the word Gnome ( later Noldor ) is an emendation from Goblin .
</item 9>

<item 10>
Orc (Middle-earth)
About the goblins of The Hobbit , Tolkien wrote : They are not based on direct experience of mine ; but owe , I suppose , a good deal to the goblin tradition
... especially as it appears in George MacDonald , except for the soft feet which I never believed in . Middle - earth terms for Orcs ( edit ) In the High -
elven tongue Quenya , the word for `` Orc '' was urco , plural urqui , meaning `` bogey '' , or `` bogeyman '' , that is , something that provokes fear . In the
Grey - elven tongue Sindarin , it was orch , plural yrch . In the Dwarven tongue Khuzdul , it was rukhs , plural rakhâs . In the language of the Drúedain or
Wild Men , it was gorgûn . In the Black Speech of Mordor , the equivalent was Uruk , as can be seen in Uruk - hai , `` Orc - folk '' . Orc itself is from
Rohirric and the Hobbit - language , which shared linguistic roots , but the term is clearly related to the older Elvish words .
</item 10>
=== END ITEM id=16b6b751bae71942 ===

=== ITEM id=ee20b5bcd66f87d8 ===
Gold sentences and facts:
Sentence 0: On Earth , Ivan 's Ecto - Morphicons are completely unearthed , and he unleashes them on Angel Grove , ordering the parents to commit suicide at the construction site . Fred , Bulk , Skull and the other kids head to the construction site to save their parents . The Rangers return with their new animal - themed Ninja Zords and destroy one of Ivan 's Ecto - Morphicons . Ivan takes control of the other and battles the Rangers himself . The Rangers lead Ivan into space right into the path of Ryan 's Comet , which destroys him . His destruction breaks the hypnosis and the parents are reunited with their children . The Rangers then use the Great Power to restore the Command Center and resurrect Zordon .
  Fact 0.0: On Earth, Ivan's Ecto-Morphicons are completely unearthed.
  Fact 0.1: Ivan unleashes the Ecto-Morphicons on Angel Grove.
  Fact 0.2: Ivan orders the parents to commit suicide at the construction site.
  Fact 0.3: Fred, Bulk, Skull and the other kids head to the construction site to save their parents.
  Fact 0.4: The Rangers return with their new animal-themed Ninja Zords.
  Fact 0.5: The Rangers destroy one of Ivan's Ecto-Morphicons.
  Fact 0.6: Ivan takes control of the other Ecto-Morphicon.
  Fact 0.7: Ivan battles the Rangers himself.
  Fact 0.8: The Rangers lead Ivan into space, right into the path of Ryan's Comet.
  Fact 0.9: Ryan's Comet destroys Ivan.
  Fact 0.10: Ivan's destruction breaks the hypnosis.
  Fact 0.11: The parents are reunited with their children.
  Fact 0.12: The Rangers use the Great Power to restore the Command Center.
  Fact 0.13: The Rangers use the Great Power to resurrect Zordon.

Retrieved items:
<item 1>
Mighty Morphin Power Rangers: The Movie
When Fred Kelman , a friend of the Rangers ' , discovers his father missing , he finds him working at the construction site and discovers Ivan 's plans . On
Phaedos , the Rangers are almost killed by the Tengu , but are rescued by Dulcea , Phaedos ' Master Warrior . She initially tells them to leave for their own
safety , but after hearing of Zordon 's plight , she agrees to help them and takes them to an ancient ruined temple where the Rangers will have to overcome
obstacles to acquire the power of the Ninjetti . Dulcea awakens each Rangers ' animal spirit : Aisha is the bear , Rocky is the ape , Billy is the wolf ,
Kimberly is the crane , Adam is the frog and Tommy is the falcon . The Rangers make their way to the Monolith housing the Great Power , defeating its guardians
, and retrieve the Great Power . On Earth , Ivan 's Ecto - Morphicons are completely unearthed , and he unleashes them on Angel Grove , ordering the parents to
commit suicide at the construction site . Fred , Bulk , Skull and the other kids head to the construction site to save their parents .
</item 1>

<item 2>
Mighty Morphin Power Rangers: The Movie
He felt that the characters , with the exception of Ivan Ooze , lacked personalities , and that the scenes of monsters rampaging through the city hearkened back
to the worst Japanese monster films . Mick LaSalle of the San Francisco Chronicle found the fights `` only adequately choreographed , '' called the battle in
the climax `` a complete disaster '' and stating that it made no sense in timing , that protagonists were not very intelligent , and the actors playing them
unremarkable . Home media ( edit ) This section does not cite any sources . Please help improve this section by adding citations to reliable sources . Unsourced
material may be challenged and removed . ( May 2015 ) ( Learn how and when to remove this template message ) The film was released on VHS and LaserDisc in late
1995 and then as a double feature with 1997 's Turbo : A Power Rangers Movie on a double - sided DVD in 2001 by 20th Century Fox Home Entertainment . Bonus
features included a theatrical trailer and a `` Making Of '' featurette . The film was then released separately on a single - sided DVD in 2003 .
</item 2>

<item 3>
Mighty Morphin Power Rangers: The Movie
The New York Times . Retrieved 2010 - 08 - 07 . Jump up ^ `` Mighty Morphin Power Rangers : The Movie '' . RogerEbert.com . June 30 , 1995 . Retrieved 2010 - 08
- 07 . Jump up ^ Lasalle , Mick ( 1995 - 06 - 30 ) . `` Mighty Mindless ' Rangers ' '' . San Francisco Chronicle . Retrieved 2010 - 08 - 25 . External links (
edit ) Mighty Morphin Power Rangers : The Movie on IMDb Power Rangers Media TV series Saban Entertainment Mighty Morphin Power Rangers ( 1993 -- 1995 ; 2010 )
Season 1 2010 re-version Alien Rangers ( 1996 ) Zeo ( 1996 ) Episodes Turbo ( 1997 ) Episodes in Space ( 1998 ) Episodes Lost Galaxy ( 1999 ) Episodes
Lightspeed Rescue ( 2000 ) Episodes Time Force ( 2001 ) Episodes Disney Wild Force ( 2002 ) Episodes Ninja Storm ( 2003 ) Episodes Dino Thunder ( 2004 )
Episodes S.P.D. (
</item 3>

<item 4>
Mighty Morphin Power Rangers: The Movie
The Pink Ranger David Yost as Billy Cranston , The Blue Ranger Paul Schrier as Farkas `` Bulk '' Bulkmeier Jason Narvy as Eugene `` Skull '' Skullovitch Paul
Freeman as Ivan Ooze Gabrielle Fitzpatrick as Dulcea Nicholas Bell as Zordon Peta - Maree Rixon as Alpha 5 Jean Paul Bell as Mordant Kerry Casey as Goldar Mark
Ginther as Lord Zedd Julia Cortez as Rita Repulsa Jamie Croft as Fred Kelman Paul Goddard and Robert Simper as Construction workers Voices ( edit ) Kerrigan
Mahan as Goldar Robert L. Manahan as Zordon Robert Axelrod as Lord Zedd Barbara Goodson as Rita Repulsa Richard Wood as Alpha 5 Martin G. Metcalf as Mordant
Music ( edit ) See also : Mighty Morphin Power Rangers The Movie : Original Soundtrack Album and Mighty Morphin Power Rangers The Movie : Original Motion
Picture Score Adaptations in other media ( edit ) This section does not cite any sources . Please help improve this section by adding citations to reliable
sources . Unsourced material may be challenged and removed .
</item 4>

<item 5>
Mighty Morphin Power Rangers: The Movie
Fred , Bulk , Skull and the other kids head to the construction site to save their parents . The Rangers return with their new animal - themed Ninja Zords and
destroy one of Ivan 's Ecto - Morphicons . Ivan takes control of the other and battles the Rangers himself . The Rangers lead Ivan into space right into the
path of Ryan 's Comet , which destroys him . His destruction breaks the hypnosis and the parents are reunited with their children . The Rangers then use the
Great Power to restore the Command Center and resurrect Zordon . In a mid-credits scene , Goldar briefly lounges in Zedd 's throne being served by Mordant only
to panic when Zedd and Rita appear having been released after Ivan was destroyed . Cast ( edit ) Karan Ashley as Aisha Campbell , The Yellow Ranger Johnny Yong
Bosch as Adam Park , The Black Ranger Steve Cardenas as Rocky DeSantos , The Red Ranger Jason David Frank as Tommy Oliver , The White Ranger Amy Jo Johnson as
Kimberly Hart , The Pink Ranger David Yost as Billy Cranston ,
</item 5>

<item 6>
Mighty Morphin Power Rangers: The Movie
Mighty Morphin Power Rangers : the Movie - wikipedia Mighty Morphin Power Rangers : the Movie Jump to : navigation , search `` Power Rangers : The Movie ''
redirects here . For the 2015 fan film , see Power / Rangers . For the 2017 film , see Power Rangers ( film ) .
</item 6>

<item 7>
Mighty Morphin Power Rangers: The Movie
Much like the television season that followed the release , it used concepts from the Japanese Super Sentai series Kyoryu Sentai Zyuranger , Ninja Sentai
Kakuranger . It is the first Power Rangers production from Saban Entertainment not to feature any archived footage from Super Sentai . Filming took place in and
around Sydney and Queensland , Australia . It was released by 20th Century Fox on June 30 , 1995 . The film grossed $66.43 million worldwide , but received
middling and polarizing reviews from critics . Contents ( hide ) 1 Plot 2 Cast 2.1 Voices 3 Music 4 Adaptations in other media 5 Release 5.1 Critical reception
6 Home media 7 References 8 External links Plot ( edit ) The Power Rangers participate with Bulk and Skull in a charity skydive for the Angel Grove observatory
, in anticipation of Ryan 's Comet which is scheduled to pass by in two days . Bulk and Skull miss the target landing zone and accidentally land on a
construction site where a giant egg has been unearthed .
</item 7>

<item 8>
Mighty Morphin Power Rangers: The Movie
Lord Zedd , Rita Repulsa , Goldar , and Mordant arrive at the construction site and crack open the egg , releasing Ivan Ooze after 6,000 years , a morphological
being who ruled Earth with an iron fist before he was overthrown by Zordon and a group of young warriors . Ivan lays siege to the Rangers ' Command Center and
incapacitates Zordon , robbing the Rangers of their powers . As the Rangers return to the Command Center , they find it destroyed and Zordon dying . Zordon 's
assistant Alpha 5 sends the Rangers to the distant planet Phaedos to obtain the Great Power and save Zordon . On the Moon , Ivan usurps Rita and Zedd , trapping
them in a snow globe , then sends his Tengu warriors to Phaedos and begins building an army . He uses children to bring his ooze to their parents , and it
hypnotizes them into becoming his workforce to dig up his Ecto - Morphicon Titans , twin war machines built during his reign .
</item 8>

<item 9>
Mighty Morphin Power Rangers: The Movie
For the 2017 film , see Power Rangers ( film ) . Mighty Morphin Power Rangers : The Movie Theatrical release poster Directed by Bryan Spicer Produced by Haim
Saban Shuki Levy Suzanne Todd Screenplay by Arne Olsen Story by John Kamps Arne Olsen Starring Karan Ashley Johnny Yong Bosch Steve Cardenas Jason David Frank
Amy Jo Johnson David Yost Jason Narvy Paul Schrier Paul Freeman Music by Graeme Revell Cinematography Paul Murphy Edited by Wayne Wahrman Production company
Saban Entertainment Toei Company Distributed by 20th Century Fox Release date June 30 , 1995 ( 1995 - 06 - 30 ) Running time 95 minutes Country United States
Language English Budget $15 million Box office $66.4 million Mighty Morphin Power Rangers : The Movie ( also known as Power Rangers : The Movie ) is a 1995
American superhero film based on the television series Mighty Morphin Power Rangers . It stars the ensemble cast of Karan Ashley , Johnny Yong Bosch , Steve
Cardenas , Jason David Frank , Amy Jo Johnson , and David Yost alongside the villains cast from the original series and Paul Freeman as Ivan Ooze .
</item 9>

<item 10>
Mighty Morphin Power Rangers: The Movie
Unsourced material may be challenged and removed . ( May 2015 ) ( Learn how and when to remove this template message ) Four different video game titles based on
the film were released for the Super NES , Sega Genesis , Game Boy , and Game Gear . Marvel Comics released a comic book adaptation and a photo comic book
adaptation of the film in September 1995 . The comic book was printed with two different covers : one featuring fully morphed Rangers and the other featuring
them in their Ninjetti uniforms . Release ( edit ) In its opening weekend , the film earned $13,104,788 , coming in fourth behind Apollo 13 and holdovers
Pocahontas and Batman Forever . It ultimately grossed $66,433,194 against a $15 million budget , making it a financial success . Critical reception ( edit ) The
film holds a 41 % `` Rotten '' rating based on 34 reviews on the review aggregator website Rotten Tomatoes , though there is no summarized consensus given for
it .
</item 10>
=== END ITEM id=ee20b5bcd66f87d8 ===

=== ITEM id=d959d07c7c20ddba ===
Gold sentences and facts:
Sentence 0:  U2 did not play the song live until 2 July 2009, when they performed it on the second concert of their U2 360° Tour in Barcelona.
  Fact 0.0: U2 did not play the song live until 2 July 2009.
  Fact 0.1: U2 performed the song on 2 July 2009 on the second concert of their U2 360° Tour in Barcelona.
Sentence 1: The U2 360° Tour was a worldwide concert tour by rock band U2.
  Fact 1.0: The U2 360° Tour was a worldwide concert tour.
  Fact 1.1: The U2 360° Tour was by rock band U2.
Sentence 2:  The concerts featured the band playing "in the round" on a circular stage, allowing the audience to surround them on all sides.
  Fact 2.0: The U2 360° Tour concerts featured the band playing 'in the round'.
  Fact 2.1: The U2 360° Tour concerts used a circular stage.
  Fact 2.2: The circular stage allowed the audience to surround the band on all sides.

Retrieved items:
<item 1>
Native Tour
The Native Tour (also known as the Native Summer Tour in North America or Native Fall Tour in Europe) is the third headlining concert tour by American pop-rock
band, OneRepublic in support of their third studio album, "Native" (2013).

 OneRepublic were joined on the Native Summer leg of the tour by, The Script and American Authors, and on the European "Native Fall Tour" leg by Kongos.

 The tour has traveled across five continents; Asia, Europe, Oceania, North America, and Africa.

 The tour began on April 2, 2013, in Milan, Italy and finished on September 20, 2015, in São Paulo, Brazil.
</item 1>

<item 2>
List of Demi Lovato live performances
American singer Demi Lovato has embarked six concert tours and performed live at various award ceremonies and television shows.

 Her debut promotional tour in 2008, Demi Live!

 Warm Up Tour was based in North America only and supported her debut studio album, "Don't Forget" (2008).

 At the same year, Lovato served as one of the opening acts for Jonas Brothers on their fifth concert tour, Burnin' Up Tour.

 Lovato also served as one of the opening acts for Avril Lavigne on her third concert tour, The Best Damn World Tour on selected dates in North America.

 In 2009, Lovato performed as the opening act on the Jonas Brothers World Tour 2009 with Jonas Brothers during the South American and European legs, before she
continued to tour her first headlining tour, during Summer 2009, promoting her debut album "Don't Forget" and her sophomore album "Here We Go Again".

 The tour featured opening acts, David Archuleta, Jordan Pruitt and KSM.

 In 2010, Lovato performed as the opening act on Jonas Brothers' Live in Concert World Tour 2010.
</item 2>

<item 3>
Escape Tour
The Escape Tour was a concert tour by the American rock band Journey.

 It was one of Journey's most successful concert tours, in support of their first number one album, "Escape".

 The tour included six consecutive sold out dates at the Pine Knob Theatre in Detroit, and four straight sold out shows at the Los Angeles Forum, and Chicago's
Rosemont Horizon.

 Journey also made an appearance on July 2, 1982 at the Rose Bowl in Pasadena, California with Blue Öyster Cult, Triumph and Aldo Nova.

 The 8 ⁄ -month tour took Journey through Japan and North America.

 Point Blank, Billy Squier, the Greg Kihn Band and Loverboy were the opening acts during the tour.
</item 3>

<item 4>
OU812 Tour
The OU812 Tour was a concert tour by hard rock band Van Halen.

 It was the second tour to include dates in Japan, and was the second with Sammy Hagar as vocalist (who had settled into the role more by this point).

 It followed the Monsters of Rock Tour 1988, which had formed the first part of the promotion for the "OU812" album.
</item 4>

<item 5>
Apocalyptic Love World Tour
The Apocalyptic Love World Tour is the second concert tour by ex-Guns N' Roses lead guitarist Slash as a solo artist.

 The tour features the same backing band that toured with Slash during his first solo tour, though this time the act is billed as "Slash featuring Myles Kennedy
and The Conspirators".

 The tour is in support of Slash's second solo album "Apocalyptic Love", which features Myles Kennedy handling lead vocal duties on all songs, as well as his
touring band members: bassist Todd Kerns, drummer Brent Fitz and rhythm guitarist Frank Sidoris.
</item 5>

<item 6>
The Year of the Voyager
The Year Of The Voyager is a double DVD/CD released by Nevermore.

 It was released in Europe on October 20, 2008 and in North America on November 25, 2008 via Century Media.

 The set covers the "This Godless Endeavor" touring cycle, starting with live footage from the U.S. Gigantour 2005, the Metal Mania festival 2006 in Poland, the
Wacken Open Air festival in 2006 in Germany and the main DVD show recorded at the Zeche in Bochum, Germany.

 Bonus material includes two songs from Century Media USA 10th Anniversary Party 2001, all promo videos and an interview with singer Warrel Dane which was
recorded at the Roax Film Studios in Berlin in the spring of 2008.
</item 6>

<item 7>
Rock &amp; Roll Over Tour
Rock and Roll Over Tour is a concert tour by the American hard rock group Kiss.

 It began November 24, 1976 (shortly after the release of the Rock and Roll Over album) and ended April 4, 1977.

 It was on this tour where the band performed for the first time at Madison Square Garden on 2/18/77 - a venue all four members of the band had long dreamed of
playing (February 18, 1977).

 The band also performed in Japan for the first time on this tour.

 They played Budokan Hall four nights in a row breaking the previous concert attendance record set by The Beatles.

 On December 12, 1976 Ace Frehley suffered a severe electrical shock on stage which delayed the concert.

 The delay lasted about fifteen minutes and then resumed; Ace was able to finish the show despite having lost feeling in one of his hands.

 Being inspired by the event, Ace wrote the song "Shock Me" which appeared on Kiss' next album release Love Gun (1977).

 It is the first Kiss song in which Ace sings lead vocals.
</item 7>

<item 8>
The Ride Tour
The Ride Tour is the ongoing second concert tour by English indie rock band Catfish and the Bottlemen, in support of the group's second studio album "The Ride".

 The tour was announced in February 2016 and began on 4 April 2016, in Glasgow, United Kingdom at the O2 Academy Glasgow.

 The tour is planned to travel across Europe and North America with a total of 50 shows planned so far.

 On 22 February 2016, the band announced an April 2016 stint of shows in UK, including Glasgow, Halifax, Southend On Sea, Doncaster, London and Brighton.

 The band will also headline several festivals across the UK throughout the summer, including Liverpool's 'Sound City' in May 2016, Bristol's Summer Series in
July 2016 and Manchester's Castlebowl in July 2016.

 On 14 March 2016 it was announced that the band will play several dates in North America in June 2016.
</item 8>

<item 9>
Rock &amp; Roll Over Tour
It is the first Kiss song in which Ace sings lead vocals.

 This was the first tour on which "Beth" was performed live; instead of being played by the entire band, it was sung solo by drummer Peter Criss to a recording
of the instrumental track from the Destroyer album.
</item 9>

<item 10>
Psycho Circus World Tour
They used a translator on stage to let the crowd understand exactly what Stanley was saying.

 At the end of the performance, the band ignited all of the pyrotechnics at once; as a result, they were banned from performing in Bremen.

 Ticket sales for this tour were notably slower than the previous Reunion Tour, with many of the smaller market shows underselling and a second North American
leg for the summer of 1999 cancelled all together, the band ultimatly decided on embarking on a Farewell tour in the new millennium.
</item 10>

<item 11>
Ceremonials Tour
The Ceremonials Tour was the second concert tour by English indie rock band Florence and the Machine.

 The tour included performances at Music festivals because it is lead singer Florence Welch's favourite way to perform live.

 Welch had originally planned to spend over one year touring for "Ceremonials" (their previous tour lasted almost three and a half years) before announcing that
the December 2012 dates would be the final performances of the tour.

 On 25 February 2013 it was announced that Florence and the Machine would be playing at the Coke Live Music Festival in Poland on 10 August 2013, and on 26
March 2013 it was announced that the band would be playing at Chime for Change's "The Sound of Change Live" concert at London's Twickenham Stadium alongside
Beyoncé, Ellie Goulding and Haim, amongst others.
</item 11>

<item 12>
On Broadway: Act One – October 28th, 1987
On Broadway: Act One – October 28th, 1987 is a three-CD live album by the Jerry Garcia Band and the Jerry Garcia Acoustic Band, two music groups led by Grateful
Dead guitarist and singer Jerry Garcia.

 It contains three complete sets of music, recorded at the Lunt-Fontanne Theatre in New York City on October 28, 1987.

 It was released by ATO Records on June 23, 2015.
</item 12>

<item 13>
Psycho Circus World Tour
This ultimately happened only at the first concert at Dodger Stadium.

 Peter Criss later said that it didn't work out because the circus performers wanted equal billing and that some had even wanted to use KISS' backstage dressing
room.

 "2,000 Man" was played to bring in the new Millennium at the 1999/2000 New Year's Eve show at Vancouver, advertised at the time as being recorded for Alive IV.

 The Vancouver show was also notable as being the first time the original members had played non-original band era material live in concert – "I Love It Loud",
"Lick It Up" and "Heaven's on Fire" were added to the setlist and subsequently played on the Farewell Tour.

 "Forever" was listed on concert setlists at the Vancouver show but was not played.

 It was thought at the time it may have been intended as a Paul Stanley solo version prior to "Black Diamond".

 One notable show on the tour was the March 12 Bremen, Germany, show.

 After the opening song, Paul Stanley announced that the local fire marshall had banned Kiss from using any pyrotechnics during the show.
</item 13>

<item 14>
Psycho Circus World Tour
Psycho Circus World Tour was a Kiss concert tour in 1998–2000.

 It was the first concert tour in history to have 3-D visual effects.

 The Smashing Pumpkins opened at the Dodger Stadium show only, in costume as The Beatles for the Halloween night performance.

 The Dodger Stadium show was streamed live on the internet as well as a radio broadcast.

 Two songs, "Psycho Circus" and "Shout It Out Loud", were screened live on Fox television as part of the "Kiss Live: The Ultimate Halloween Party" special.

 The vast majority of songs in the setlist were played on the previous Alive/Worldwide concert dates, leading to some frustration from fans expecting the return
of classic songs not played on the previous tour.

 Peter Criss was quoted in Metal Edge magazine at the time as wanting to add "Parasite" to the setlist.

 The tour was initially hyped as having circus-style acts as pre-show entertainment.

 This ultimately happened only at the first concert at Dodger Stadium.
</item 14>

<item 15>
Range Life (song)
The single was not commercially released in the USA; it was issued by the band's UK label at the time, Big Cat.

 Both B-sides are outtakes from the "Crooked Rain, Crooked Rain" sessions and are included on the 2004 of that album.

 This song was one of many to be included in the group's greatest hits album "".
</item 15>

<item 16>
U2 360° Tour
The U2 360° Tour was a worldwide concert tour by rock band U2.

 Launched in support of the group's 2009 album "No Line on the Horizon", the tour visited stadiums from 2009 through 2011.

 The concerts featured the band playing "in the round" on a circular stage, allowing the audience to surround them on all sides.

 To accommodate the stage configuration, a large four-legged structure nicknamed "The Claw" was built above the stage, with the sound system and a cylindrical,
expanding video screen on top of it.

 At 164 ft tall, it was the largest stage ever constructed.

 U2 claimed that the tour would be "the first time a band has toured in stadiums with such a unique and original structure."
</item 16>

<item 17>
The Ride Tour
The band are also scheduled to play several European festivals this year, including Scotland's T in the Park, Spain's Benicàssim festival, Cumbria's Kendal
Calling in July 2016, Cornwall's Boardmasters Festival in August 2016 and Germany's Lollapalooza in September 2016.

 The band will also support Welsh rock band Stereophonics on their Wrexham, Racecourse Ground stadium gig in July 2016, as part of their Keep the Village Alive
tour.
</item 17>

<item 18>
Let Rock Rule Tour
The Let Rock Rule Tour was a concert tour by American hard rock band Aerosmith that featured Slash (with Myles Kennedy and the Conspirators) as the opening act.

 The tour sent both acts to various locations across North America from July to September 2014 and included two festival concerts and eighteen regular concerts.

 In addition, Aerosmith performed a private show in the middle of the tour.

 Slash with Myles Kennedy & the Conspirators did not perform at Rock Fest in Wisconsin or at the private show, but performed at all of the other concerts.
</item 18>

<item 19>
Because We Can (concert tour)
Because We Can was a concert tour by American rock band, Bon Jovi.

 The tour was in support of the band's twelfth studio album "What About Now".

 The tour was named after the lead single from "What About Now".

 All five major continents were visited during the 2013 tour.

 The tour saw the band travel to Wales for the first time since their 2001 One Wild Night Tour and was also the first time since their 1995 These Days Tour that
the band returned to Africa for two dates in South Africa.

 Furthermore, this tour was the first time in the band's 30-year history that they visited Bulgaria and Poland.

 The tour ranked 1st on Pollstar's annual "Top 100 Mid Year Worldwide Tours".

 It earned $142.1 million from 60 shows.

 At the end of 2013, the tour placed 1st on Pollstar's "Top 100 Worldwide Tours", grossing $259.5 million from 102 shows.
</item 19>

<item 20>
World on Fire World Tour
The World on Fire World Tour is the third concert tour by lead guitarist Slash as a solo artist, which started in July 2014 and was scheduled to resume in late
2015, in support of Slash's third solo album "World on Fire".

 The tour features the same backing band that performed with Slash during his two last tours, billed as "Slash featuring Myles Kennedy and The Conspirators",
featuring Myles Kennedy handling lead vocal, bassist Todd Kerns, drummer Brent Fitz and rhythm guitarist Frank Sidoris.
</item 20>
=== END ITEM id=d959d07c7c20ddba ===

=== ITEM id=2e762c1b7951de9f ===
Gold sentences and facts:
Sentence 0: Season Episodes Originally aired First aired Last aired 17 September 13 , 1969 ( 1969 - 09 - 13 ) January 17 , 1970 ( 1970 - 01 - 17 ) 8 September 12 , 1970 ( 1970 - 09 - 12 ) October 31 , 1970 ( 1970 - 10 - 31 ) 16 September 9 , 1978 December 23 , 1978
  Fact 0.0: The table lists 17 episodes with first airing on September 13, 1969 and last airing on January 17, 1970.
  Fact 0.1: The table lists 8 episodes with first airing on September 12, 1970 and last airing on October 31, 1970.
  Fact 0.2: The table lists 16 episodes with first airing on September 9, 1978 and last airing on December 23, 1978.

Retrieved items:
<item 1>
List of Scooby-Doo, Where Are You! episodes
5 5 `` Decoy for a Dognapper '' Indian Witch Doctor and Ghost of Geronimo / Buck Masters October 11 , 1969 ( 1969 - 10 - 11 ) When a series of local dognappings
alarms prize - winning dog trainer Buck Masters , the gang offers to have Scooby - Doo pose as a decoy to catch the dognappers . However , their plan works too
well as Scooby is himself dognapped , leading the gang to discover that the dognappers appear to be under the command of a ghostly Indian witch doctor . 6 6 ``
What the Hex Going On ? '' Ghost of Elias Kingston / Stuart Weatherby October 18 , 1969 ( 1969 - 10 - 18 ) The kids pay a visit to their friend Sharon Weatherby
, whose Uncle Stuart has been cursed by the ghost of the family 's neighbor , Elias Kingston . When Uncle Stuart disappears altogether , Mystery , Inc. ventures
into the abandoned and allegedly haunted Kingston Mansion next door , in search of him and the ghost .
</item 1>

<item 2>
List of Scooby-Doo, Where Are You! episodes
banner , as the revival series was cancelled . 35 10 `` The Creepy Creature of Vulture 's Claw '' Mantis Creature / Professor Greer November 11 , 1978 ( 1978 -
11 - 11 ) The gang discovers a humanoid mantis creature roaming around Vulture 's Claw Botanical Gardens . 36 11 `` The Diabolical Disc Demon '' The Phantom /
Ace Decade November 18 , 1978 ( 1978 - 11 - 18 ) The kids discovers the Diabolical Disc Demon . He wants a half - finished song of a missing writer and will
stop at nothing to get it . 37 12 `` Scooby 's Chinese Fortune Kooky Caper '' Moon Monster / Uncle Chin November 25 , 1978 ( 1978 - 11 - 25 ) The gang runs into
The Moon Monster . There are rumors that if you run into his shadow , you will be turned into stone .
</item 2>

<item 3>
List of Scooby-Doo, Where Are You! episodes
is a Saturday morning cartoon produced by Hanna - Barbera . Contents ( hide ) 1 Series overview 2 Episodes 2.1 Season 1 ( 1969 -- 70 ) 2.2 Season 2 ( 1970 ) 2.3
Season 3 ( 1978 ) ( Revival ) 3 References Series overview ( edit ) Season Episodes Originally aired First aired Last aired 17 September 13 , 1969 ( 1969 - 09 -
13 ) January 17 , 1970 ( 1970 - 01 - 17 ) 8 September 12 , 1970 ( 1970 - 09 - 12 ) October 31 , 1970 ( 1970 - 10 - 31 ) 16 September 9 , 1978 December 23 , 1978
Episodes ( edit ) Season 1 ( 1969 -- 70 ) ( edit ) No . overall No. in season Title Villain ( s ) Original air date `` What a Night for a Knight '' Black Knight
/ Mr.
</item 3>

<item 4>
List of Scooby-Doo, Where Are You! episodes
This is initially the series finale and the last episode under the Scooby - Doo , Where Are You ! name until September , 1978 . Season 3 ( 1978 ) ( revival ) (
edit ) Note : Only the first nine episodes of the sixteen episode 1978 season of Scooby - Doo , listed below , were broadcast under the Scooby - Doo , Where are
You ! name . The revival series was canceled afterward , and the remaining seven episodes , that were intended for the revival , were instead broadcast during
the Scooby 's All - Stars block , and all sixteen were rerun during this block and later syndicated as part of The Scooby - Doo Show . See List of The Scooby -
Doo Show episodes for the entire season run and The Scooby - Doo Show for proper production credits . No . overall No. in season Title Villain ( s ) Original
air date 26 `` Watch Out ! The Willawaw ! ''
</item 4>

<item 5>
List of Scooby-Doo, Where Are You! episodes
episodes ( 1969 -- 1970 ) The New Scooby - Doo Movies episodes ( 1972 -- 73 ) The Scooby - Doo Show episodes ( 1976 -- 78 ) Scooby - Doo and Scrappy - Doo (
1979 -- 1980 ) Scooby - Doo and Scrappy - Doo ( 1980 -- 82 ) The New Scooby and Scrappy - Doo Show / The New Scooby - Doo Mysteries ( 1983 -- 84 ) The 13 Ghosts
of Scooby - Doo ( 1985 ) A Pup Named Scooby - Doo episodes ( 1988 -- 1991 ) What 's New , Scooby - Doo ? episodes ( 2002 -- 06 ) Shaggy & Scooby - Doo Get a
Clue ! episodes ( 2006 -- 08 ) Scooby - Doo ! Mystery Incorporated episodes ( 2010 -- 13 ) Be Cool , Scooby - Doo !
</item 5>

<item 6>
List of Scooby-Doo, Where Are You! episodes
Wickles September 13 , 1969 ( 1969 - 09 - 13 ) While walking home from the movies , Shaggy and Scooby - Doo discover a black suit of armor in a pickup truck ,
and the gang deliver it to the local museum . The kids later break into the museum to search for clues , after learning that the archaeologist who was
transporting the suit is missing , and they find that the knight 's armor has come to life . `` Hassle in the Castle '' Phantom of Vasquez / Bluestone the Great
September 20 , 1969 ( 1969 - 09 - 20 ) The gang goes out on a boating expedition , but gets lost in a fog and crashes their boat on the mysterious Haunted Isle
. They decide to venture to the abandoned Vázquez Castle on the island for help , but instead encounter a transparent phantom running loose , who threatens them
to leave the island and never return .
</item 6>

<item 7>
List of Scooby-Doo, Where Are You! episodes
21 `` Scooby 's Night with a Frozen Fright '' Caveman / Professor Wayne Seven Days a Week October 3 , 1970 ( 1970 - 10 - 03 ) While out fishing , Shaggy and
Scooby - Doo hook a two - million - year - old caveman frozen in a block of ice , which the gang learns was lost at sea during a violent storm . They take the
caveman to the Oceanland aquarium , but when someone melts the ice block and the caveman goes on the rampage , the gang decides to stick around and investigate
. 22 5 `` Haunted House Hang - Up '' Headless Spectre / Penrod Stillwall , Phantom / Asa Shanks Love the World October 10 , 1970 ( 1970 - 10 - 10 ) The Mystery
Machine overheats in front of an old spooky mansion , and the gang goes to look for help , but finds out that the house is being haunted by the Headless Spectre
, a terrifying phantom with no head . The mystery gets even stranger when they begin to hear knocking sounds and clues leading to a treasure .
</item 7>

<item 8>
List of Scooby-Doo, Where Are You! episodes
`` A Clue for Scooby - Doo '' Ghost of Captain Cutler / Captain Cutler September 27 , 1969 ( 1969 - 09 - 27 ) The kids ' beach party is interrupted by a ghost
in a glowing deep sea - diving suit , who they think is connected with the disappearance of several yachts . The mystery leads the gang to a bay known as `` The
Graveyard of Ships '' where they have a run - in with the ghost . `` Mine Your Own Business '' Miner 49er / Hank October 4 , 1969 ( 1969 - 10 - 04 ) Thanks to
Shaggy reading the map upside down , the sleuths end up in Gold City , an old mining town , haunted by the ghost of a miner from 1849 who is said to wander the
mines looking for the last vein of gold .
</item 8>

<item 9>
List of Scooby-Doo, Where Are You! episodes
in Arabian Nights ( 1994 ) Scooby - Doo : Behind the Scenes ( 1998 ) Night of the Living Doo ( 2001 ) Scooby - Doo ! Spooky Games ( 2012 ) Scooby - Doo !
Haunted Holidays ( 2012 ) Scooby - Doo ! and the Spooky Scarecrow ( 2013 ) Scooby - Doo ! Mecha Mutt Menace ( 2013 ) Scooby - Doo ! Ghastly Goals ( 2014 )
Scooby - Doo ! and the Beach Beastie ( 2015 ) Lego Scooby - Doo ! Knight Time Terror ( 2015 ) Direct - to - video films Scooby - Doo on Zombie Island ( 1998 )
Scooby - Doo ! and the Witch 's Ghost ( 1999 ) Scooby - Doo and the Alien Invaders ( 2000 ) Scooby - Doo and the Cyber Chase ( 2001 ) Scooby - Doo ! and the
Legend of the Vampire ( 2003 ) Scooby - Doo !
</item 9>

<item 10>
List of Scooby-Doo, Where Are You! episodes
( 2015 -- 18 ) Package shows and programming blocks The Scooby - Doo / Dynomutt Hour ( 1976 -- 77 ) Scooby 's All - Star Laff - A-Lympics / Scooby 's All -
Stars ( 1977 -- 78 ) The Richie Rich / Scooby - Doo Show ( 1980 -- 81 ) The Scooby & Scrappy - Doo / Puppy Hour ( 1982 ) Scary Scooby Funnies ( 1984 -- 85 )
Scooby 's Mystery Funhouse ( 1985 -- 86 ) Television films and specials Hanna - Barbera 's All - Star Comedy Ice Revue ( 1978 ) Scooby Goes Hollywood ( 1979 )
Scooby - Doo Meets the Boo Brothers ( 1987 ) Scooby - Doo and the Ghoul School ( 1988 ) Scooby - Doo ! and the Reluctant Werewolf ( 1988 ) Hanna - Barbera 's
50th : A Yabba Dabba Doo Celebration ( 1989 ) Scooby - Doo !
</item 10>
=== END ITEM id=2e762c1b7951de9f ===

=== ITEM id=f8b97bd8a40d30ce ===
Gold sentences and facts:
Sentence 0: The park lies in the north - east of South Africa , in the eastern parts of Limpopo and Mpumalanga provinces . Phalaborwa , Limpopo is the only town in South Africa that borders the Kruger National Park . It is one of the largest national parks in the world , with an area of 19,485 square kilometres ( 7,523 sq mi ) . The park is approximately 360 kilometres ( 220 mi ) long , and has an average width of 65 kilometres ( 40 mi ) . At its widest point , the park is 90 kilometres ( 56 mi ) wide from east to west .
  Fact 0.0: The Kruger National Park lies in the north-east of South Africa.
  Fact 0.1: The Kruger National Park lies in the eastern parts of Limpopo and Mpumalanga provinces.
  Fact 0.2: Phalaborwa, Limpopo is the only town in South Africa that borders the Kruger National Park.
  Fact 0.3: The Kruger National Park is one of the largest national parks in the world.
  Fact 0.4: The Kruger National Park has an area of 19,485 square kilometres (7,523 sq mi).
  Fact 0.5: The Kruger National Park is approximately 360 kilometres (220 mi) long.
  Fact 0.6: The Kruger National Park has an average width of 65 kilometres (40 mi).
  Fact 0.7: At its widest point, the Kruger National Park is 90 kilometres (56 mi) wide from east to west.
Sentence 1: Kruger National Park is one of the largest game reserves in Africa . It covers an area of 19,485 square kilometres ( 7,523 sq mi ) in the provinces of Limpopo and Mpumalanga in northeastern South Africa , and extends 360 kilometres ( 220 mi ) from north to south and 65 kilometres ( 40 mi ) from east to west . The administrative headquarters are in Skukuza . Areas of the park were first protected by the government of the South African Republic in 1898 , and it became South Africa 's first national park in 1926 .
  Fact 1.0: Kruger National Park is one of the largest game reserves in Africa.
  Fact 1.1: Kruger National Park covers an area of 19,485 square kilometres (7,523 sq mi).
  Fact 1.2: Kruger National Park is in the provinces of Limpopo and Mpumalanga.
  Fact 1.3: Kruger National Park is in northeastern South Africa.
  Fact 1.4: Kruger National Park extends 360 kilometres (220 mi) from north to south.
  Fact 1.5: Kruger National Park extends 65 kilometres (40 mi) from east to west.
  Fact 1.6: The administrative headquarters of Kruger National Park are in Skukuza.
  Fact 1.7: Areas of Kruger National Park were first protected by the government of the South African Republic in 1898.
  Fact 1.8: Kruger National Park became South Africa's first national park in 1926.
Sentence 2: Kruger National reserve IUCN category II ( national park ) Burchell 's zebra in a Kruger landscape Location of the park ( red area ) in South Africa Location Limpopo and Mpumalanga provinces , South Africa Nearest city Nelspruit ( southern ) Phalaborwa ( central ) Coordinates 24 ° 0 ′ 41 '' S 31 ° 29 ′ 7 '' E ﻿ / ﻿ 24.01139 ° S 31.48528 ° E ﻿ / - 24.01139 ; 31.48528 Coordinates : 24 ° 0 ′ 41 '' S 31 ° 29 ′ 7 '' E ﻿ / ﻿ 24.01139 ° S 31.48528 ° E ﻿ / - 24.01139 ; 31.48528 Area 19,485 km ( 7,523 sq mi ) Established 31 May 1926 ( 1898 ) Visitors 1,336,981 ( in 2004 ) Governing body South African National Parks www.sanparks.org/parks/kruger/
  Fact 2.0: Kruger National Reserve is IUCN category II (national park).
  Fact 2.1: Kruger National Reserve is located in Limpopo and Mpumalanga provinces, South Africa.
  Fact 2.2: The nearest city to Kruger National Reserve is Nelspruit (southern).
  Fact 2.3: The nearest city to Kruger National Reserve is Phalaborwa (central).
  Fact 2.4: Kruger National Reserve has coordinates 24°0′41''S 31°29′7''E / 24.01139°S 31.48528°E.
  Fact 2.5: Kruger National Reserve has an area of 19,485 km (7,523 sq mi).
  Fact 2.6: The infobox lists Kruger National Reserve as established on 31 May 1926, with 1898 given in parentheses.
  Fact 2.7: Kruger National Reserve had 1,336,981 visitors in 2004.
  Fact 2.8: Kruger National Reserve is governed by South African National Parks.
  Fact 2.9: The website for Kruger National Reserve is www.sanparks.org/parks/kruger/.

Retrieved items:
<item 1>
Kruger National Park
including black mamba , african rock pythons , and 3000 crocodiles . Amphibians and fish ( edit ) Thirty - three species of amphibians are found in the Park ,
as well as 50 fish species . A Zambesi shark , Carcharhinus leucas , also known as the bull shark , was caught at the confluence of the Limpopo and Luvuvhu
Rivers in July 1950 . Zambezi sharks tolerate fresh water and can travel far up rivers like the Limpopo . Anti-poaching measures ( edit ) Kruger is not exempt
from the threat of poaching that many other African countries have faced . Many poachers are in search of ivory from rhino and elephant tusks . The park 's
anti-poaching unit consists of 650 SANParks game rangers , assisted by the SAPS and the SANDF ( including the SAAF ) . As of 2013 , the park is equipped with
two drones borrowed from Denel and two Aérospatiale Gazelle helicopters , donated by the RAF to augment its air space presence .
</item 1>

<item 2>
Kruger National Park
981 ( in 2004 ) Governing body South African National Parks www.sanparks.org/parks/kruger/ Kruger National Park is one of the largest game reserves in Africa .
It covers an area of 19,485 square kilometres ( 7,523 sq mi ) in the provinces of Limpopo and Mpumalanga in northeastern South Africa , and extends 360
kilometres ( 220 mi ) from north to south and 65 kilometres ( 40 mi ) from east to west . The administrative headquarters are in Skukuza . Areas of the park
were first protected by the government of the South African Republic in 1898 , and it became South Africa 's first national park in 1926 . To the west and south
of the Kruger National Park are the two South African provinces of Limpopo and Mpumalanga . In the north is Zimbabwe , and to the east is Mozambique . It is now
part of the Great Limpopo Transfrontier Park , a peace park that links Kruger National Park with the Gonarezhou National Park in Zimbabwe , and with the Limpopo
National Park in Mozambique .
</item 2>

<item 3>
Kruger National Park
24139 ° E ﻿ / - 25.02500 ; 31.24139 ﻿ ( Phabeni Gate ) Paul Kruger Gate on the R536 road from Hazyview 24 ° 58 ′ 53 '' S 31 ° 29 ′ 7 '' E ﻿ / ﻿ 24.98139 ° S
31.48528 ° E ﻿ / - 24.98139 ; 31.48528 ﻿ ( Paul Kruger Gate ) Orpen Gate on the R531 road from Klaserie 24 ° 28 ′ 33 '' S 31 ° 23 ′ 27 '' E ﻿ / ﻿ 24.47583 ° S
31.39083 ° E ﻿ / - 24.47583 ; 31.39083 ﻿ ( Orpen Gate ) Phalaborwa Gate on the R71 road from Phalaborwa 23 ° 56 ′ 44 '' S 31 ° 9 ′ 54 '' E ﻿ / ﻿ 23.94556 ° S
31.16500 ° E ﻿ / - 23.94556 ; 31.
</item 3>

<item 4>
Kruger National Park
3 Red bush - willow and mopane veld 4.1. 4 Shrub mopane veld 4.2 Birds 4.3 Mammals 4.4 Reptiles 4.5 Amphibians and fish 5 Anti-poaching measures 5.1 Poachers
5.2 Rhino horn 5.3 Ivory stocks 5.4 Other 6 Accommodation and facilities 6.1 Rest camps 6.2 Designated private lodges 6.3 Bushveld camps 6.4 Restaurants 7 Gates
to the Kruger Park 8 Wilderness trails 9 Gallery 10 See also 11 References 12 External links History ( edit ) Main article : History of the Kruger National Park
Pre-reserve ( -- 1898 ) ( edit ) The area that the park covers today was part of the last wild frontier in the eastern half of Transvaal before the Second Anglo
- Boer War . Paul Kruger , President of the Republic of South Africa at the time , proclaimed the area , which was inhabited by the Tsonga people , a sanctuary
for the protection of its wildlife .
</item 4>

<item 5>
Kruger National Park
South African National Parks ( SANParks ) announced the establishment of franchise restaurants in several rest camps . Mugg & Bean restaurants have been
established at Lower Sabie , Olifants and Letaba rest camps . Wimpy restaurants have been established at Pretoriuskop and Satara rest camps . Skukuza 's Selati
Station Grill House has been replaced by Ciao ! and Skukuza 's main camp restaurant and take away will be run by Cattle Baron and Bistro . This decision was
controversial , with some people welcoming the improvement in food services , and others viewing the introduction of franchises as detracting from the purpose
of the Kruger Park . Gates to the Kruger Park ( edit ) North & South Gates Kruger National Park Pafuri Gate ( northernmost entrance to the park ) Crocodile
Bridge ( a southern entrance to the park ) A signpost in the park The Kruger Park has the following gates : Name Road From Town Coordinates Crocodile Bridge
Gate on the extension of Rissikstreet from Komatipoort 25 ° 21 ′ 30 '' S 31 ° 53 ′ 37 '' E ﻿ / ﻿ 25.
</item 5>

<item 6>
Kruger National Park
1946 -- 1994 ( edit ) Plaque in the park . Now and then people do get killed , however , this is extremely rare . Stevenson - Hamilton was replaced by Colonel
J.A.B. Sandenbergh of the South African Air Force . During 1959 , work commenced to completely fence the park boundaries . Work started on the southern boundary
along the Crocodile River and in 1960 the western and northern boundaries were fenced , followed by the eastern boundary with Mozambique . The purpose of the
fence was to curb the spread of diseases , facilitate border patrolling and inhibit the movement of poachers . The Makuleke area in the northern part of the
park was forcibly taken from the Makuleke people by the government in 1969 and about 1500 of them were relocated to land to the south so that their original
tribal areas could be integrated into the greater Kruger National Park . 1994 -- present ( edit ) In 1996 the Makuleke tribe submitted a land claim for 19,842
hectares ( 198.42 km ) in the northern part of the Kruger National Park .
</item 6>

<item 7>
Kruger National Park
That motion , introduced together with another Volksraad member by the name of R.K. Loveday , and accepted for discussion in September 1895 by a majority of one
vote , resulted in the proclamation by Paul Kruger , president of the Transvaal Republic ( South African Republic ) , on 26 March 1898 , of a `` Government
Wildlife Park . '' This park would later be known as the Sabi Game Reserve . The park was initially created to control hunting and protect the diminished number
of animals in the park . James Stevenson - Hamilton became the first warden of the reserve in 1902 . The reserve was located in the southern one - third of the
modern park . Shingwedzi Reserve , named after the Shingwedzi River and now in northern Kruger National Park , was proclaimed in 1903 . During the following
decades all the native tribes were removed from the reserve and during the 1960s the last were removed at Makuleke in the Pafuri triangle . In 1926 , Sabie Game
Reserve , the adjacent Shingwedzi Game Reserve , and farms were combined to create Kruger National Park .
</item 7>

<item 8>
Kruger National Park
and min . temperatures in ° F Precipitation totals in inches The climate of the Kruger National Park and Lowveld is subtropical . Summer days are humid and hot
. The rainy season is from September until May . The Kruger National Park website lists September and October as the driest periods , culminating in rains late
in October . The dry winter season is the ideal time to visit this region for various reasons . There is less chance of contracting malaria and the days are
milder . Viewing wildlife is more rewarding as the vegetation is more sparse and animals are drawn to the waterholes to drink every morning and evening . Flora
and Fauna ( edit ) Vegetation ( edit ) Plants life in the park consists of four main areas : Natural landscape for much of the Park Thorn trees and red bush -
willow veld ( edit ) This area lies between the western boundary and roughly the centre of the park south of the Olifants River .
</item 8>

<item 9>
Kruger National Park
During 1923 , the first large groups of tourists started visiting the Sabie Game Reserve , but only as part of the South African Railways ' popular `` Round in
Nine '' tours . The tourist trains used the Selati railway line between Komatipoort on the Mozambican border and Tzaneen in Limpopo Province . The tour included
an overnight stop at Sabie Bridge ( now Skukuza ) and a short walk , escorted by armed rangers , into the bush . It soon became a highlight of the tour and it
gave valuable support for the campaign to proclaim the Sabie Game Reserve as a national park . Kruger National Park ( 1926 -- 1946 ) ( edit ) After the
proclamation of the Kruger National Park in 1926 , the first three tourist cars entered the park in 1927 , jumping to 180 cars in 1928 and 850 cars in 1929 .
Warden James Stevenson - Hamilton retired on 30 April 1946 , after 44 years as warden of the Kruger Park and its predecessor , the Sabi Sabi Game Reserve . 1946
-- 1994 ( edit ) Plaque in the park .
</item 9>

<item 10>
Kruger National Park
16500 ° E ﻿ / - 23.94556 ; 31.16500 ﻿ ( Phalaborwa Gate ) Punda Maria Gate on the R524 road from Thohoyandou 22 ° 44 ′ 18 '' S 31 ° 0 ′ 33 '' E ﻿ / ﻿ 22.73833 °
S 31.00917 ° E ﻿ / - 22.73833 ; 31.00917 ﻿ ( Punda Maria Gate ) Pafuri Gate on the R525 road from Musina 22 ° 24 ′ 1 '' S 31 ° 2 ′ 29 '' E ﻿ / ﻿ 22.40028 ° S
31.04139 ° E ﻿ / - 22.40028 ; 31.04139 ﻿ ( Pafuri Gate ) Wilderness trails ( edit ) Nine different trails are on offer in the Kruger National Park . Some are
overnight and they last several days in areas of wilderness virtually untouched by humans . There are no set trails in the wilderness areas ; a visitor walks
along paths made by animals or seeks out new routes through the bush .
</item 10>

<item 11>
Kruger National Park
There are webcams set up to observe the wildlife . The park stopped culling elephants in 1994 and tried translocating them , but by 2004 the population had
increased to 11,670 elephants , by 2006 to approximately 13,500 , by 2009 to 11,672 , and by 2012 to 16,900 . The park 's habitats can only sustain about 8,000
elephants . The park started an attempt at using contraception in 1995 , but has stopped that due to problems with delivering the contraceptives and upsetting
the herds . Kruger supports packs of the endangered African wild dog , of which there are thought to be only about 400 in the whole of South Africa . Wildlife
Population As of 2009 Species Count ( 2009 ) Count ( 2010 ) Black Rhinoceros 350 590 - 660 Blue Wildebeest 9,612 11,500 Burchell 's zebra 17,797 26,500 Bushbuck
500 500 Cape buffalo 27,000 37,500 Eland 300 460 Elephant 11,672 13,
</item 11>

<item 12>
Kruger National Park
fin24.com/Companies/TravelAndLeisure/Kruger-Park-closes-as-eateries-move-in-20131216 External links ( edit ) Find more aboutKruger National Parkat Wikipedia 's
sister projects Media from Wikimedia Commons Travel guide from Wikivoyage Map all coordinates using : OpenStreetMap Google Maps Download coordinates as : KML
GPX Kruger National Park official website Webcams in the Kruger National parks of South Africa Addo Elephant Agulhas ǀAi - ǀAis / Richtersveld Augrabies
Bontebok Camdeboo Garden Route Golden Gate Highlands Karoo Kgalagadi Kruger Mapungubwe Marakele Mokala Mountain Zebra Namaqua Table Mountain Tankwa Karoo
Tsitsikamma West Coast VIAF : 151887382 ISNI : 0000 0001 2186 0681 GND : 4098727 - 9 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Kruger_National_Park&oldid=837962811 '' Categories : IUCN Category II Protected areas established in 1926 Kruger
National Park National parks of South
</item 12>

<item 13>
Kruger National Park
Kruger National Park - Wikipedia Kruger National Park Jump to : navigation , search Kruger National reserve IUCN category II ( national park ) Burchell 's zebra
in a Kruger landscape Location of the park ( red area ) in South Africa Location Limpopo and Mpumalanga provinces , South Africa Nearest city Nelspruit (
southern ) Phalaborwa ( central ) Coordinates 24 ° 0 ′ 41 '' S 31 ° 29 ′ 7 '' E ﻿ / ﻿ 24.01139 ° S 31.48528 ° E ﻿ / - 24.01139 ; 31.48528 Coordinates : 24 ° 0 ′
41 '' S 31 ° 29 ′ 7 '' E ﻿ / ﻿ 24.01139 ° S 31.48528 ° E ﻿ / - 24.01139 ; 31.48528 Area 19,485 km ( 7,523 sq mi ) Established 31 May 1926 ( 1898 ) Visitors
1,336,981 ( in 2004 ) Governing body South African National Parks www.sanparks.
</item 13>

<item 14>
Kruger National Park
The larger communities include Bosbokrand , Acornhoek , Hazyview , Hoedspruit , Komatipoort , Malelane , Marloth Park , Nelspruit and Phalaborwa . Accommodation
and facilities ( edit ) The Kruger National Park has 21 rest camps , as well as two private lodge concessions , and 15 designated private safari lodges . The
concessions are parcels of land operated by private companies in partnership with communities , who outsource the operation of private lodges . Camping in the
park has become popular with tourists and backpackers because it is much less expensive , and open to anyone , requiring no special permission to partake . Rest
camps ( edit ) Mopani 's view over Pioneer Dam . Orpen Rest Camp . A tent in Tamboti Tented Camp . Bateleur Bushveld Camp Berg - en - Dal Camp Biyamiti Bushveld
Camp Boulders Bush Camp Balule Camp , near Olifants Camp Crocodile Bridge Camp Letaba Camp Lower Sabie Camp Malelane Camp Maroela Camp ,
</item 14>

<item 15>
Kruger National Park
Today it is against the law to farm or hunt animals in that area . James Stevenson Hamilton noted many kraals along the Sabi River and also further north beyond
the Letaba River although the north was sparsely populated compared to the south . Many of the local natives were employed by Railway companies trying to
connect Pretoria and Maputo during the end of the 19th century . The proclaimed area , called Makuleke , was returned to the Tsonga people in 1998 . Since then
the Kruger National Park has paid royalties to the Tsonga , which is collected as a tribal fee from tourists . Sabi game Reserve ( 1898 -- 1926 ) ( edit ) In
1895 , Jakob Louis van Wyk introduced in the Volksraad of the old South African Republic a motion to create the game reserve . The area proposed extended from
the Olifants River to the Sabi River in the north . That motion , introduced together with another Volksraad member by the name of R.K.
</item 15>

<item 16>
Kruger National Park
It is one of the largest national parks in the world , with an area of 19,485 square kilometres ( 7,523 sq mi ) . The park is approximately 360 kilometres ( 220
mi ) long , and has an average width of 65 kilometres ( 40 mi ) . At its widest point , the park is 90 kilometres ( 56 mi ) wide from east to west . To the
north and south of the park two rivers , the Limpopo and the Crocodile respectively , act as its natural boundaries . To the east the Lebombo Mountains separate
it from Mozambique . Its western boundary runs parallel with this range , roughly 65 kilometres ( 40 mi ) distant . The park varies in altitude between 200
metres ( 660 ft ) in the east and 840 metres ( 2,760 ft ) in the south - west near Berg - en - Dal . The highest point in the park is here , a hill called
Khandzalive . Several rivers run through the park from west to east , including the Sabie , Olifants , Crocodile , Letaba , Luvuvhu and Limpopo Rivers .
</item 16>

<item 17>
Kruger National Park
000 37,500 Eland 300 460 Elephant 11,672 13,700 Giraffe 5,114 9,000 Greater Kudu 5,798 9,500 Hippopotamus 3,000 3,100 Impala 150,000 120,000 Lichtenstein 's
Hartebeest 50 Mountain Reedbuck 150 Nyala 300 Roan Antelope 90 Sable Antelope 290 Warthog 3,500 Waterbuck 5,000 5,500 White Rhinoceros 7,000 to 12,000 10,500
African wild dog 150 Cheetah 120 120 Crocodile 4,420 Leopard 2,000 1,000 Lion 2,800 1,600 Spotted hyena 2,000 3,500 Pride of lions in Kruger National Park
Reptiles ( edit ) Kruger houses 114 species of reptile , including black mamba , african rock pythons , and 3000 crocodiles .
</item 17>

<item 18>
Kruger National Park
The land was given back to the Makuleke people , however , they chose not to resettle on the land but to engage with the private sector to invest in tourism ,
thus resulting in the building of several game lodges . In the late 1990s , the fences between the Kruger Park and Klaserie Game Reserve , Olifants Game Reserve
and Balule Game Reserve were dropped and incorporated into the Greater Kruger Park with 40 000 hectares added to the Reserve . In 2002 , Kruger National Park ,
Gonarezhou National Park in Zimbabwe , and Limpopo National Park in Mozambique were incorporated into a peace park , the Great Limpopo Transfrontier Park .
Location and geography ( edit ) Geography of the Kruger National Park Olifants River Luvuvhu and Limpopo rivers at Crookes Corner in Pafuri triangle The park
lies in the north - east of South Africa , in the eastern parts of Limpopo and Mpumalanga provinces . Phalaborwa , Limpopo is the only town in South Africa that
borders the Kruger National Park .
</item 18>

<item 19>
Kruger National Park
South Africa 's 22,000 white and black rhinos , of which 12,000 are found in Kruger , represent some 93 % of these species ' world population . Ivory stocks (
edit ) Kruger experienced significant elephant poaching in the 1980s , which has since abated . It holds over 48 tons of ivory in storage . According to
Convention on the International Trade in Endangered Species of Wild Flora and Fauna ( CITES ) , it is allowed to sell 30 tons . Following approval by CITES , 47
metric tons of stockpiled ivory from Kruger were auctioned on 6 November 2008 . The sale fetched approximately US $6.7 million which will be used towards
increasing anti-poaching activity . The average price for the 63 lots on auction was US $142 / kg . Other ( edit ) It is foreseen that the placement of wire
traps to procure meat would eventually become the most challenging form of poaching . A scheme has been proposed to reward adjacent communities with the
proceeds of game sales in return for their cooperation in game preservation .
</item 19>

<item 20>
Kruger National Park
Automated movement sensors relay intrusions along the Mozambique border to a control center , and a specialist dog unit has been introduced . Buffer zones have
been established along the border with Mozambique , from where many poachers have infiltrated the park , as an alternative to costly new fences . The original
150 km long fences were dropped in 2002 to establish the Great Limpopo Transfrontier Park . The national anti-poaching committee oversees all activities and
coordinates interested parties . Poachers ( edit ) Kruger 's big game poachers operate with night vision instruments and large caliber rifles , fitted with
suppressors and sophisticated telescopic sights . They are mostly Mozambique citizens that initiate their carefully planned incursions from the Mozambique
border region . In 2012 some 200 poachers were apprehended , while about 30 were killed in skirmishes . In July 2012 , a Kruger game ranger and policeman were
the first to die in an anti-poaching operation , while other employees reported intimidation by poachers . A Kruger personnel strike affected some anti-poaching
operations , and a few employees have been directly implicated .
</item 20>
=== END ITEM id=f8b97bd8a40d30ce ===
