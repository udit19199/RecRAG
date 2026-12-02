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

=== ITEM id=b5ec8f6d745b6619 ===
Gold sentences and facts:
Sentence 0: Deadpool 2 is scheduled to be released in the United States on May 18 , 2018 . A sequel , Deadpool 3 , is in development .
  Fact 0.0: Deadpool 2 is scheduled to be released in the United States on May 18, 2018.
  Fact 0.1: A sequel, Deadpool 3, is in development.

Retrieved items:
<item 1>
Graph query row:
movie: Deadpool 3
release_date: None
</item 1>

<item 2>
Deadpool 2
Retrieved November 19 , 2016 . Jump up ^ Sneider , Jeff ( October 28 , 2016 ) . `` ' Deadpool 2 ' eyes ' John Wick ' director David Leitch to replace Tim Miller
( Exclusive ) '' . Mashable . Archived from the original on May 24 , 2017 . Retrieved October 28 , 2016 . ^ Jump up to : Grobar , Matt ( January 11 , 2017 ) .
`` ' Deadpool ' Scribes Rhett Reese & Paul Wernick On This Awards Season 's Biggest Surprise Candidate '' . Deadline.com . Archived from the original on May 24
, 2017 . Retrieved May 24 , 2017 . Jump up ^ Goldberg , Matt ( January 13 , 2017 ) . `` ' Deadpool 2 ' Writers on Laying the Foundation for ' X-Force ' '' .
Collider.com . Archived from the original on May 24 , 2017 . Retrieved May 24 , 2017 . Jump up ^ Goldberg , Matt ( January 13 , 2017 ) .
</item 2>

<item 3>
Deadpool 2
Retrieved May 24 , 2017 . Jump up ^ Lang , Brent ( April 14 , 2016 ) . `` ' Deadpool 2 ' Confirmed With Ryan Reynolds , Director Tim Miller Returning '' .
Variety . Archived from the original on May 24 , 2017 . Retrieved April 15 , 2016 . ^ Jump up to : Gonzales , Umberto ; Maglio , Tony ( October 22 , 2016 ) . ``
' Deadpool 2 ' Drama : Here 's What Ryan Reynolds and Director Tim Miller Clashed Over ( Exclusive ) '' . TheWrap . Archived from the original on May 24 , 2017
. Retrieved October 23 , 2016 . ^ Jump up to : Stack , Tim ( December 8 , 2016 ) . `` Ryan Reynolds on Deadpool 2 and new director David Leitch '' .
Entertainment Weekly . Archived from the original on May 24 , 2017 . Retrieved May 24 , 2017 . Jump up ^ Weintraub , Steve ( June 24 , 2016 ) .
</item 3>

<item 4>
Deadpool 2
Retrieved December 16 , 2017 . External links Official website Deadpool 2 on IMDb Deadpool Fabian Nicieza Rob Liefeld Supporting characters Agent X Avengers
Blind Al Bob , Agent of Hydra Sandi Brandenberg Cable Copycat Death Domino Emrys Killebrew Negasonic Teenage Warhead Outlaw Shiklah Siryn Spider - Man Weasel
Wolverine X-Men Antagonists Ajax Black Box Black Swan Black Talon Black Tom Cassidy Bullseye Doctor Bong Dracula Hit - Monkey Flag - Smasher Juggernaut Madcap
Sabretooth Slayback Taskmaster T - Ray Thanos Trapster Typhoid Mary Publications Cable & Deadpool Mrs. Deadpool and the Howling Commandos Wolverine and Deadpool
In other media Deadpool ( video game ) Deadpool ( film ) accolades box office records soundtrack No Good Deed Deadpool 2 Related articles 5 Ronin Gwenpool Mercs
for Money X-Force Deathstroke X-Men in other media Films X-Men X2 X-Men : The Last Stand soundtrack X-Men Origins : Wolverine X-Men : First Class The Wolverine
X-Men : Days of Future Past Deadpool soundtrack X-Men : Apocalypse Logan Deadpool 2 X-Men : Dark Phoenix The New Mutants Development of Gambit Characters
</item 4>

<item 5>
Deadpool 2
By April 26 , opening weekend industry projections had reached upwards of $150 million . Sequel By November 2016 , with development underway on Deadpool 2 , Fox
was also planning Deadpool 3 , which was said to include the team X-Force . With the confirmation that Leitch would direct Deadpool 2 , it was revealed that Fox
was looking for a separate filmmaker to direct Deadpool 3 . In March 2017 , Reese clarified that though Deadpool 2 sets - up the X-Force team , a future film
focused on the team would be separate from Deadpool 3 , `` so I think we 'll be able to take two paths . ( X-Force ) is where we 're launching something bigger
, but then ( Deadpool 3 is ) where we 're contracting and staying personal and small . '' After the proposed acquisition of 21st Century Fox by Disney was
announced in December 2017 , Disney CEO Bob Iger said that Deadpool would be integrated with the Marvel Cinematic Universe under Disney , and that the company
would be willing to make future R - rated Deadpool films `` as long as we let the audiences know what 's coming '' .
</item 5>

<item 6>
Deadpool 2
Officially titling the film Deadpool 2 , the trailer also revealed that Crews was portraying Bedlam ; that Delaney was in the film , portraying Peter ; and that
Bill Skarsgård also had a role . The film 's final trailer , released a month later , confirmed that Lewis Tan would portray Shatterstar , joining Domino ,
Bedlam , and Peter as members of the X-Force in the film . Music Deadpool composer Junkie XL chose not to return for the sequel due to Miller 's departure . In
October 2017 , Tyler Bates was hired to write the score for the film . Release Deadpool 2 is set to be released in the United States on May 18 , 2018 . It was
previously scheduled for release on June 1 of that year . Marketing For the Fox presentation at CineEurope 2017 in June , Reynolds made a video message
featuring himself in costume as Deadpool from the film 's set . The first teaser poster , which pays homage to Norman Rockwell 's 1943 painting Freedom from
Want , was released that November .
</item 6>

<item 7>
Deadpool 2
Retrieved November 21 , 2017 . Jump up ^ Couch , Aaron ; McMillan , Graeme ; Parker , Ryan ; Nicieza , Fabian ( November 15 , 2017 ) . `` ' Deadpool 2 '
Delivered Something Completely Out of Left Field '' . The Hollywood Reporter . Archived from the original on November 16 , 2017 . Retrieved November 16 , 2017 .
Jump up ^ Haring , Bruce ( February 4 , 2018 ) . `` ' Deadpool 2 ' Skips Expensive Trailer , Live Tweets Through The Super Bowl '' . Deadline.com . Archived
from the original on February 5 , 2018 . Retrieved February 5 , 2018 . Jump up ^ Mendelson , Scott ( March 22 , 2018 ) . `` Witty ( But Generic ) ' Deadpool 2 '
Trailer Finally Spills The Beans '' . Forbes . Archived from the original on March 23 , 2018 . Retrieved March 23 , 2018 .
</item 7>

<item 8>
Deadpool 2
Jump up ^ Eisenberg , Eric ( March 21 , 2017 ) . `` Why Deadpool 3 And X-Force Will Be Very Different Projects '' . CinemaBlend . Archived from the original on
May 24 , 2017 . Retrieved May 24 , 2017 . Jump up ^ White , Peter ; Hayes , Dade ( December 14 , 2017 ) . `` Disney - Fox Deal : Bob Iger Discusses Digital
Future , James Murdoch , Hulu and $2 B Cost Savings '' . Deadline.com . Archived from the original on December 16 , 2017 . Retrieved December 16 , 2017 . Jump
up ^ Couch , Aaron ( December 14 , 2017 ) . `` ' Deadpool ' Can Stay R - Rated at Disney , Says Bob Iger '' . The Hollywood Reporter . Archived from the
original on December 16 , 2017 . Retrieved December 16 , 2017 .
</item 8>

<item 9>
Deadpool 2
In January 2018 , the film 's release was moved up to May 18 , 2018 . A month later , Terry Crews was revealed to have a role in the film , the character
Shatterstar was confirmed to be appearing , and the production returned to Vancouver for six days of reshoots under a new working title , Daisy . While some
reports emerged by mid-March claiming that the reshoots were due to poor audience responses during test screenings of the film , and consisted of sweeping
changes , the film was soon confirmed to be testing better than the original did , up to 98 out of 100 over three different tests ( compared to a maximum score
of 91 during tests of the first film ) . Because of this , the reshoots were adding more of the elements that audiences responded positively to , including
additional material featuring Cable and Domino . By the end of the month , two hours - worth of filming had taken place in Los Angeles for a then - secret cameo
appearance , and the film 's first full trailer was released .
</item 9>

<item 10>
Deadpool 2
The Hollywood Reporter . Archived from the original on June 21 , 2017 . Retrieved June 22 , 2017 . Jump up ^ Carter , Justin ( November 9 , 2017 ) . `` Deadpool
2 : Wade & Cable Stuff The Bird on Sequel 's First Poster '' . Comic Book Resources . Archived from the original on November 16 , 2017 . Retrieved November 16 ,
2017 . Jump up ^ Diaz , Eric ( November 9 , 2017 ) . `` DEADPOOL 2 Poster Gets in the Holiday Spirit '' . Nerdist . Archived from the original on November 16 ,
2017 . Retrieved November 16 , 2017 . Jump up ^ Ong , Thuy ( November 17 , 2017 ) . `` Watch Deadpool paint and shoot things in the new teaser trailer '' . The
Verge . Archived from the original on November 21 , 2017 . Retrieved November 21 , 2017 .
</item 10>

<item 11>
Deadpool 2
Cable 's inclusion in the potential sequel was confirmed by the character Deadpool , breaking the fourth wall , in the post-credit scene of the first film .
Domino , a character with connections to Cable in the comics , was also believed to be featured in the sequel . By the first film 's release , 20th Century Fox
had green - lit a sequel , with writers Rhett Reese and Paul Wernick returning to write the screenplay . Though director Tim Miller and producer / star Ryan
Reynolds were not confirmed for the sequel at the time , Fox was `` intent on keeping the creative team together '' . Miller and Reynolds ' involvement was
confirmed at the 2016 CinemaCon that April , though Miller had still not formally signed on to direct the sequel yet . He began work developing the script with
the writers , while Reynolds had signed a new contract granting him `` casting approval and other creative controls '' . It has to tonally and stylistically be
as fresh and original ( as the first film ) . That 's a big challenge especially because they had 10 years to gestate on the first movie and we do n't have that
kind of time on the second movie .
</item 11>

<item 12>
Deadpool 2
The pair confirmed that Stefan Kapičić 's Colossus , Brianna Hildebrand 's Negasonic Teenage Warhead , and Karan Soni 's Dopinder would be returning from the
first film to `` make at least an appearance '' , and that the film would not be exploring the details of Cable 's convoluted comic origins . By the next month
, it had been noted that there had been few announcements from Fox regarding the film , and that a release date had not yet been set which was seen as unusual
for sequels to popular films ( often studios `` announce sequels far too soon and with no idea what will happen '' ) , with the issue deemed to be the film 's
script . Reynolds , Reese , and Wernick had been `` bunkered down , working on the script together , trying to cross the finish line and create something
everyone is excited to make '' . At that time , Goddard joined the project to consult on the script . By the beginning of March 2017 , Michael Shannon had been
in the running to portray Cable , but no longer could due to a scheduling conflict .
</item 12>

<item 13>
Deadpool 2
Retrieved June 13 , 2017 . ^ Jump up to : Marsan , Eddie ( @ eddiemarsan ) ( August 23 , 2017 ) . `` The kids visited me at work on # Deadpool2. Ryan made them
feel so special . I 'm officially the coolest Dad in the world '' ( Tweet ) . Archived from the original on August 23 , 2017 . Retrieved August 23 , 2017 -- via
Twitter . Jump up ^ Chitwood , Adam ( September 15 , 2015 ) . `` Simon Kinberg on ' Deadpool ' Rough Cut , Sequel Talks , and Cable '' . Collider.com . Archived
from the original on May 24 , 2017 . Retrieved September 18 , 2015 . Jump up ^ Gonzales , Umberto ( February 26 , 2016 ) . `` EXCLUSIVE : Guess WHO Else Is
Coming In The DeadPool Sequel ! '' . Heroic Hollywood . Archived from the original on May 24 , 2017 . Retrieved May 24 , 2017 .
</item 13>

<item 14>
Deadpool 2
During filming , stunt woman Joi `` SJ '' Harris died in a motorcycle accident . Deadpool 2 is scheduled to be released in the United States on May 18 , 2018 .
A sequel , Deadpool 3 , is in development . Contents ( hide ) 1 Premise 2 Cast 3 Production 3.1 Development 3.2 Pre-production 3.3 Filming 3.4 Post-production 4
Music 5 Release 5.1 Marketing 6 Box office projection 7 Sequel 8 References 9 External links Premise Deadpool forms a team of mutants called the X-Force to
protect young mutant Russell from the time - traveling soldier Cable . Cast Ryan Reynolds as Wade Wilson / Deadpool : A wisecracking mercenary with accelerated
healing but severe scarring over his body after undergoing an experimental regenerative mutation . He forms the X-Force , a team of mutants . Josh Brolin as
Nathan Summers / Cable : A time travelling cybernetic mutant soldier , `` in many ways the opposite of Deadpool '' .
</item 14>

<item 15>
Deadpool 2
Reynolds , a fan of Leitch 's John Wick , said the director `` really understands those Deadpool sensibilities and where we need to take the franchise from here
. '' He added that Leitch `` can make a movie on an ultra tight minimal budget look like it was shot for 10 -- 15 times what it cost . '' Pre-production Reese
and Wernick had completed multiple drafts of the script by January 2017 , saying , `` It 's taken different twists and turns , but it 's really coalescing '' ;
the film was still on track to begin filming that year . The pair felt a responsibility to explore the team X-Force , which includes Deadpool , Cable , and
Domino in the comics , with Reese saying the sequel 's purpose `` is not to set up X-Force ( but ) it will likely set up X-Force . '' He did clarify that though
the film will be `` populated with a lot of characters ... it is still Deadpool 's movie '' .
</item 15>

<item 16>
Deadpool 2
: Next Dimension X-Men Legends X-Men Legends II : Rise of Apocalypse X-Men : The Official Game X-Men : Destiny Wolverine Wolverine Wolverine : Adamantium Rage
X-Men : Wolverine 's Rage X2 : Wolverine 's Revenge X-Men Origins : Wolverine Characters in other media Apocalypse Cyclops Gambit Magneto Jean Grey Professor X
Psylocke Rogue Storm Wolverine See also X-Men storylines X-Men comics Live - action theatrical films based on Marvel Comics Franchises Ant - Man Ant - Man Ant -
Man and the Wasp Avengers The Avengers Avengers : Age of Ultron Avengers : Infinity War Untitled Avengers film production Blade Blade Blade II Blade : Trinity
Captain America Captain America ( serial ) Captain America ( 1990 ) Captain America : The First Avenger Captain America : The Winter Soldier Captain America :
Civil War Daredevil Daredevil Elektra Deadpool Deadpool Deadpool 2 Fantastic Four The Fantastic Four ( 1994 ) Fantastic Four ( 2005 ) Fantastic Four : Rise of
the Silver Surfer Fantastic Four ( 2015 ) Ghost Rider Ghost Rider Ghost Rider : Spirit of Vengeance Guardians of the Galaxy Guardians of the Galaxy Guardians of
the Galaxy Vol.
</item 16>

<item 17>
Deadpool 2
Deadpool 2 - wikipedia Deadpool 2 Jump to : navigation , search Deadpool 2 Teaser poster Directed by David Leitch Produced by Simon Kinberg Ryan Reynolds Lauren
Shuler Donner Written by Rhett Reese Paul Wernick Ryan Reynolds Based on Deadpool by Rob Liefeld Fabian Nicieza Starring Ryan Reynolds Josh Brolin Morena
Baccarin Julian Dennison Zazie Beetz T.J. Miller Brianna Hildebrand Jack Kesy Stefan Kapičić Music by Tyler Bates Cinematography Jonathan Sela Edited by Craig
Alpert Elísabet Ronaldsdóttir Production company Marvel Entertainment The Donners ' Company Genre Films Distributed by 20th Century Fox Release date May 18 ,
2018 ( 2018 - 05 - 18 ) ( United States ) Country United States Language English Deadpool 2 is an upcoming American superhero film based on the Marvel Comics
character Deadpool , distributed by 20th Century Fox . It is intended to be the eleventh installment in the X-Men film series , and a sequel to the 2016 film
Deadpool .
</item 17>

<item 18>
Deadpool 2
Josh Brolin emerged as a `` surprise contender '' to play Cable in April , ahead of Shannon and Harbour , and was officially cast in the role . Brolin also
portrays the Marvel Comics character Thanos , in the Marvel Cinematic Universe . Leslie Uggams confirmed that she would be reprising her role of Blind Al from
the first film , while Fox gave the sequel a June 1 , 2018 release date . Noting the release date , Leitch wanted to ensure that the film `` was worthy of a
summer tentpole movie , and we knew we were going to be wedged in between some big films '' , specifically wanting to expand the action and make the general
feeling of the film `` bigger '' than the first one . However , he wanted the film to have the same DNA as the original `` in terms of the tone , and the fun
... I love that challenge '' of combining that with the increased scope . The film uses Deadpool 's fourth wall - breaking to reference this release period ,
with Leitch calling these comments `` definitely fresh and timely when they come up . ''
</item 18>

<item 19>
Deadpool 2
As part of a promotion for the film with beverage company Mike 's Harder , Sister Margaret 's School for Wayward Girls -- the fictional bar featured in the
films -- will be emulated in pop - ups at the Alligator Lounge in New York from April 26 -- 28 and the Slipper Clutch in Los Angeles from May 10 -- 12 . The pop
- ups will respectively serve pizza and chimichangas , traditionally Deadpool 's favorite food , as well as Deadpool - inspired Harder drinks . The campaign
also includes the chance to win a trip to the film 's premiere through Harder , and the Los Angeles pop - up will benefit the nonprofit DTLA Film Festival . Box
office projection Initial box office projections for the film in March 2018 expected it to gross $100 million over its opening weekend in the United States and
Canada , with a final domestic total expected to be lower than that of the first film ( $363 million ) at around $242 million . On April 20 , 2018 , both
Fandango and Regal Cinemas announced that Deadpool 2 was the best pre-selling R - rated film in their respective histories .
</item 19>

<item 20>
Deadpool 2
The film is directed by David Leitch from a script by Rhett Reese , Paul Wernick , and Ryan Reynolds , with Reynolds starring in the title role alongside Josh
Brolin , Morena Baccarin , Julian Dennison , Zazie Beetz , T.J. Miller , Brianna Hildebrand , Jack Kesy , and Stefan Kapičić . In Deadpool 2 , Deadpool forms
the team X-Force to protect a young mutant from Cable . Plans for a sequel to Deadpool began before that film 's release , and were confirmed in February 2016 .
Though the original creative team of Reynolds , Reese , Wernick , and director Tim Miller were quickly set to return for the second film , Miller left the
project in October 2016 due to creative differences with Reynolds , and was soon replaced by Leitch . An extensive casting search took place to fill the role of
Cable , with Brolin ultimately cast ; the casting of Beetz as Domino was also noteworthy . Filming took place in British Columbia , Canada , from June to
October 2017 . During filming , stunt woman Joi `` SJ '' Harris died in a motorcycle accident .
</item 20>
=== END ITEM id=b5ec8f6d745b6619 ===

=== ITEM id=c1ad34b99661a5e7 ===
Gold sentences and facts:
Sentence 0: Groom Lake is a salt flat in Nevada used for runways of the Nellis Bombing Range Test Site airport (KXTA).
  Fact 0.0: Groom Lake is a salt flat in Nevada.
  Fact 0.1: Groom Lake is used for runways of the Nellis Bombing Range Test Site airport.
  Fact 0.2: The Nellis Bombing Range Test Site airport has the code KXTA.
Sentence 1:  Located within the namesake Groom Lake Valley portion of the Tonopah Basin, the lake is 25 mi south of Rachel, Nevada.
  Fact 1.0: Groom Lake is located within the Groom Lake Valley portion of the Tonopah Basin.
  Fact 1.1: Groom Lake Valley is the namesake of the Groom Lake Valley portion of the Tonopah Basin.
  Fact 1.2: Groom Lake is 25 miles south of Rachel, Nevada.
Sentence 2: Rachel is a census-designated place (CDP) in Lincoln County, Nevada, United States.
  Fact 2.0: Rachel is a census-designated place (CDP).
  Fact 2.1: Rachel is in Lincoln County, Nevada, United States.

Retrieved items:
<item 1>
Salt Lake City International Airport
Salt Lake City International Airport (IATA: SLC, ICAO: KSLC, FAA LID: SLC) is a civil-military airport located about 4 miles west of Downtown Salt Lake City,
Utah in the United States.

 The airport is the closest commercial airport for more than 2.5 million people and is within a 30-minute drive of nearly 1.3 million jobs.
</item 1>

<item 2>
Angustus Labyrinthus
Angustus Labyrinthus is a complex of intersecting valleys or ridges near the Martian south pole (in the Mare Australe quadrangle), located at 81.68° S and
63.25° W.

 It was nicknamed the "Inca City" by NASA scientists due to its superficial resemblance to a ruined city.

 Like other formations in the area, the name 'Angustus' derives from a name given by Eugene Antoniadi in 1930 to an albedo feature that corresponds with the
area.

 The name was approved in 2006.
</item 2>

<item 3>
South Lake Worth Inlet
The South Lake Worth Inlet, also known as the Boynton Inlet, is an artificial cut through a barrier beach connecting the south end of the Lake Worth Lagoon in
Palm Beach County, Florida with the Atlantic Ocean.

 The inlet is 130 ft wide and 6 ft and 12 ft deep.
</item 3>

<item 4>
Lakes Region (New Hampshire)
The Lakes Region of New Hampshire is the mid-state region surrounding Lake Winnipesaukee, Winnisquam Lake, Squam Lake, and Newfound Lake.

 The area comprises all of Belknap County, the southern portion of Carroll County, the eastern portion of Grafton County, and the northern portions of Strafford
County and Merrimack County.

 The largest municipality is the city of Laconia.
</item 4>

<item 5>
Crystal Mountain (British Columbia)
Crystal Mountain Resort was a small day-use ski area near West Kelowna, British Columbia, Canada.

 It has two chairlifts and one surface lift: a GMD Mueller doublechair, a Leitner-Poma triplechair, and a Doppelmayr T-bar.

 The ski area has 30 designated groomed runs and the resort also has many different tree trails and some glades.

 Despite the smaller size of the resort, which is considerably smaller than neighbouring resorts such as Big White Ski Resort and Silver Star Mountain Resort,
the mountain is of good size and is a popular destination for both experienced and first-time skiers, snowboarders and snowshoers.

 Despite the lower elevation, the resort receives heavy snowfall each year with many powder days throughout the winter season.

 It was long known as Last Mountain Ski Resort but has since changed its name to Crystal Mountain Resort in 1992.

 Crystal Mountain Resort offers lessons for skiing and snowboarding as well as offering rentals for snowshoeing.

 It has not been in operation since 2014 due to a lift malfunction of the Blue doublechair.
</item 5>

<item 6>
Tonopah Test Range
Tonopah Test Range (TTR), is a restricted military installation located about 30 mi southeast of Tonopah, Nevada.

 It is part of the northern fringe of the Nellis Range, measuring 625 sqmi .

 Tonopah Test Range is located about 70 mi northwest of Groom Dry Lake, the home of the Area 51 facility.

 Like the Groom Lake facility, Tonopah is a site of interest to conspiracy theorists, mostly for its use of experimental and classified aircraft.

 As such, it is not the focus of alien enthusiasts, unlike its neighbor.

 It is currently used for nuclear weapons stockpile reliability testing, research and development of fusing and firing systems, and testing nuclear weapon
delivery systems.

 The airspace comprises restricted area R-4809 of the Nevada Test and Training Range and is often used for military training.
</item 6>

<item 7>
South Phoenix
South Phoenix is a region of Phoenix, Arizona, with the boundaries of the Gila River Indian Community to the south and west, 48th Street or Interstate-10
(Phoenix/Tempe and Phoenix/Chandler borders) to the east, and the Salt River to the north.

 This area includes Phoenix's following Urban Villages: South Mountain Village (aka South Mountain District) along with Laveen Village and Ahwatukee Village.

 The area is sometimes simply referred to as "the Southside" by its residents.

 Major arterial east-west streets include Broadway Road, Southern Avenue, Baseline Road, Dobbins Road, Elliott Road, Warner Road, Chandler Boulevard, and Pecos
Road, most of which connect South Phoenix with the suburbs of Tempe and Chandler.
</item 7>

<item 8>
Crystal Lake (Gilmanton, New Hampshire)
Crystal Lake is a 455 acre water body located in Belknap County in the Lakes Region of central New Hampshire, United States, in the town of Gilmanton.

 Crystal Lake is at the head of the Suncook River watershed.

 Water flows into Crystal Lake from the Belknap Range through Manning and Sunset lakes to the north.

 Water from Manning Lake enters Crystal Lake via Nelson Brook.

 Other waterways flowing into Crystal Lake include Wasson Brook and Mill Brook.

 Water flows out of a dam from the southern end of Crystal Lake via the Suncook Lakes and Suncook River to the Merrimack River.

 Shoreline development along Crystal Lake consists primarily of summer cottages, with a few year-round residents.

 Belknap Mountain and Mount Major can be seen from the shoreline.
</item 8>

<item 9>
Leviathan Mine
Leviathan Mine is a United States superfund site (CERCLIS ID: CAD98067685) at an abandoned open-pit sulfur mine located in Alpine County, California.

 The mine is located at on the eastern slope of the Sierra Nevada at about 7,000 ft elevation, 6 mi east of Markleeville and 24 mi southeast of Lake Tahoe.

 The mine site comprises approximately 250 acre of land surrounded by the Toiyabe National Forest, which is only accessible a few months a year.

 The approximately 22 million tons of sulfur ore-containing crushed rock at the mine are responsible for contaminating the Leviathan and Aspen Creek, which join
with Mountaineer Creek to form Bryant Creek which ultimately empties into the East Fork of the Carson River.

 These water bodies are listed as 303(d) impaired.

 The site location is seismically active.
</item 9>

<item 10>
Saskatchewan Highway 35
Highway 35 is a paved undivided provincial highway in the Canadian province of Saskatchewan.

 It runs from the US Border near Port of Oungre (where it meets United States Route 85) to a dead end near the north shore of Tobin Lake.

 Saskatchewan Highway 35 is about 540 km long.

 The CanAm Highway comprises Saskatchewan Highways 35, SK Hwy 39, SK Hwy 6, SK Hwy 3, SK Hwy 2 and U.S. Route 85.

 46.5 mi of SK Hwy 35 contribute to the CanAm Highway between Port of Oungre on the Canada – United States border and Weyburn.

 Mudslides, and spring flooding were huge road building and maintenance problems around Nipawin as well as along the southern portion of the route named the
"Greater Yellow Grass Marsh".

 Over 20 early dams were built until the problem was addressed with the Rafferty-Alameda Project on the Souris River and the construction of the Qu'Appelle
River Dam which have helped to eliminate washed out roads and flooded communities.
</item 10>

<item 11>
Squire Creek Country Club
The Squire Creek Country Club is a private, members-only country club located in Choudrant, Louisiana, five miles northeast of Ruston.

 Squire Creek features an 18-hole championship golf course designed by Tom Fazio.

 The course has been ranked as number one in the state of Louisiana four times, and was ranked as the No. 5 best new course in the United States by "Golf
Digest".

 Squire Creek is the home golf course for the Louisiana Tech Bulldogs golf team.

 Squire Creek offers a golf training facility, which features dual bays with retractable doors for indoor or outdoor use, motion analysis, and launch monitor.

 The Squire Creek tennis facility has 6 lighted courts (4 Hydro Courts and 2 Hard Courts).

 Squire Creek has full service golf and tennis shops.

 The Squire Creek fitness facility has 2 exercise rooms and offers massage therapy.

 The Squire Creek Clubhouse features three dining areas: the more formal Main Dining Hall, the casual 19th Hole, and the Fazio Grill.

 The Squire Creek Lodge features two floors offering a combined total of seven bedrooms.
</item 11>

<item 12>
John Skillern House
The John Skillern House is a historic cabin located 25 mi northwest of Fairfield in Camas County, Idaho, near the confluence of the Big Smokey and Little Smokey
creeks.

 The cabin was built in 1921-22 for John Skillern and his wife, who used it as a summer home and headquarters for John's large sheep ranching business.

 Skillern's wife based the cabin's rustic design off of the Old Faithful Inn in Yellowstone National Park, which is reflected in the cabin's steep roof and
covered front porch.

 The cabin's other significant rustic features include its sleeping lofts with pole railings, its horizontal log construction with exposed logs on the inner
walls, and its stone chimney.
</item 12>

<item 13>
Lake Worth station
Lake Worth is a Tri-Rail commuter rail station in Lake Worth, Florida, at the confluence of Lake Worth Road (SR 802) and Interstate 95.

 Opening to service January 9, 1989, parking is available at this station, all of which is beneath I-95 on the south side of Lake Worth Road.
</item 13>

<item 14>
Groom Range
The Groom Range is a mountain range in Lincoln County, Nevada.

 It is located within the Nevada Test and Training Range, north of Groom Dry Lake.

 The highest point in the Groom Range is 9,249 feet.

 The Groom Range is situated 26.6 miles north of the dry Groom Lake.
</item 14>

<item 15>
Lake Worth, Florida
Lake Worth is a city in Palm Beach County, Florida, United States, which takes its name from the body of water along its eastern border, originally called "Lake
Worth", and now generally known as the Lake Worth Lagoon.

 The lake itself was named for General William J. Worth, who led U.S. forces during the last part of the Second Seminole War.

 s of 2010 , the population estimated by the U.S. Census Bureau was 34,910.

 The city is included in the Miami-Fort Lauderdale-Pompano Beach Metropolitan Area, which is home to approximately 5,563,857 people.
</item 15>

<item 16>
Groom Lake (salt flat)
Groom Lake is a salt flat in Nevada used for runways of the Nellis Bombing Range Test Site airport (KXTA).

 It is located immediately north of the Area 51 USAF installation.

 The lake at 4409 ft elevation is approximately 3.7 mi from north to south and 3 mi from east to west at its widest point, and is approximately 11.3 miles in
circumference.

 Located within the namesake Groom Lake Valley portion of the Tonopah Basin, the lake is 25 mi south of Rachel, Nevada.
</item 16>

<item 17>
Eagle County Regional Airport
Eagle County Regional Airport (IATA: EGE, ICAO: KEGE, FAA LID: EGE) (Vail/Eagle Airport or the Eagle Vail Airport) is four miles (6 km) west of Eagle, Colorado.

 The airport serves its namesake Eagle County, which includes visitors to the nearby Vail and Beaver Creek ski resorts.

 It covers 632 acre and has one runway.

 The History Channel rated Eagle County Regional Airport as #8 on its list of Most Extreme Airports in July, 2010 due to the elevation, weather variability, an
approach through mountainous terrain and challenging departure procedures.

 In 2008–2009, the Airport completed a runway repaving and extension project, increasing the runway length to 9,000 feet.
</item 17>

<item 18>
Papoose Lake
Papoose Lake is a dry lake bed located in Lincoln County, Nevada, USA.

 The lake lies within the plot of land referred to as the Groom Lake facility (aka Area 51) and is a restricted area.

 The lake is located a few miles southwest of the Groom lake facility nestled adjacent the Papoose Range.
</item 18>

<item 19>
North Temple Bridge/Guadalupe (UTA station)
North Temple Bridge/Guadalupe is a light rail and commuter rail station in Salt Lake City, Utah, United States served by the Green Line of Utah Transit
Authority's (UTA) TRAX light rail system and by the "FrontRunner", UTA's commuter rail train that operates along the Wasatch Front with service from Pleasant
View in northern Weber County through Ogden, Davis County, Salt Lake City, and Salt Lake County to Provo in central Utah County.

 The Green Line provides service from the Salt Lake City International Airport to West Valley City (via Downtown Salt Lake City) and connects with the rest of
the TRAX system and UTA's S Line streetcar.

 Although the official name of the station is "North Temple Bridge/Guadalupe", it often referenced by UTA as simply North Temple.
</item 19>

<item 20>
Rachel, Nevada
Rachel is a census-designated place (CDP) in Lincoln County, Nevada, United States.

 As of the 2010 census it had a population of 54.

 As the closest habitation to the Nellis Air Force Range and Area 51, Rachel enjoys a modest celebrity, particularly among aviation enthusiasts and UFO hunters.

 North of the town is the Quinn Canyon Range, which has the ghost town of Adaven.
</item 20>
=== END ITEM id=c1ad34b99661a5e7 ===

=== ITEM id=70f6e437ee8c4659 ===
Gold sentences and facts:
Sentence 0: Roger Federer was the defending champion and successfully defended his title , defeating Marin Čilić in the final , 6 -- 2 , 6 -- 7 , 6 -- 3 , 3 -- 6 , 6 -- 1 . It was Federer 's 20th Grand Slam singles title and record - equalling sixth Australian Open men 's singles title ( tied with Roy Emerson and Novak Djokovic ) . With the win , Federer became the first male player to win at least six titles at two Grand Slam tournaments ( six at the Australian Open and eight at Wimbledon ) . Federer became the oldest man to win a Grand Slam singles title in the Open era since Ken Rosewall in 1972 . The time span between Federer 's first Grand slam glory at Wimbledon and this latest , almost 15 years , is an Open era record in the men 's singles field . This was also the 10th time that Federer has defended a Grand Slam title , with the previous time being at the 2008 US Open . Čilić became the first Croatian player to reach a singles final at the Australian Open .
  Fact 0.0: Roger Federer was the defending champion.
  Fact 0.1: Roger Federer successfully defended his title.
  Fact 0.2: Roger Federer defeated Marin Čilić in the final.
  Fact 0.3: The final score was 6-2, 6-7, 6-3, 3-6, 6-1.
  Fact 0.4: The win was Roger Federer's 20th Grand Slam singles title.
  Fact 0.5: The win was Roger Federer's record-equalling sixth Australian Open men's singles title.
  Fact 0.6: Roger Federer's sixth Australian Open men's singles title tied him with Roy Emerson and Novak Djokovic.
  Fact 0.7: With the win, Roger Federer became the first male player to win at least six titles at two Grand Slam tournaments.
  Fact 0.8: Roger Federer won six of those titles at the Australian Open.
  Fact 0.9: Roger Federer won eight of those titles at Wimbledon.
  Fact 0.10: Roger Federer became the oldest man to win a Grand Slam singles title in the Open era since Ken Rosewall won one in 1972.
  Fact 0.11: The time span between Roger Federer's first Grand Slam title at Wimbledon and his latest Grand Slam title is almost 15 years.
  Fact 0.12: That time span is an Open era record in men's singles.
  Fact 0.13: This was Roger Federer's 10th defense of a Grand Slam title.
  Fact 0.14: Roger Federer's previous Grand Slam title defense was at the 2008 US Open.
  Fact 0.15: Marin Čilić became the first Croatian player to reach a singles final at the Australian Open.
Sentence 1: Men 's Singles 2018 Australian Open Champion Roger Federer Runner - up Marin Čilić Final score 6 -- 2 , 6 -- 7 , 6 -- 3 , 3 -- 6 , 6 -- 1 Details Draw 128 ( 16 Q / 8 WC ) Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2017 Australian Open 2019 →
  Fact 1.0: The men's singles champion of the 2018 Australian Open was Roger Federer.
  Fact 1.1: The men's singles runner-up of the 2018 Australian Open was Marin Čilić.
  Fact 1.2: The 2018 Australian Open men's singles final score was 6-2, 6-7, 6-3, 3-6, 6-1.
  Fact 1.3: The 2018 Australian Open men's singles draw had 128 entries (16 qualifiers and 8 wild cards).
  Fact 1.4: The 2018 Australian Open men's singles had 32 seeds.
  Fact 1.5: The previous edition was the 2017 Australian Open.
  Fact 1.6: The next edition was the 2019 Australian Open.

Retrieved items:
<item 1>
2018 Australian Open – Men's Singles
John Isner ( First round ) 17 . Nick Kyrgios ( Fourth round ) 18 . Lucas Pouille ( First round ) 19 . Tomáš Berdych ( Quarterfinals ) 20 . Roberto Bautista Agut
( First round ) 21 . Albert Ramos - Viñolas ( Third round ) 22 . Milos Raonic ( First round ) 23 . Gilles Müller ( Third round ) 24 . Diego Schwartzman ( Fourth
round ) 25 . Fabio Fognini ( Fourth round ) 26 . Adrian Mannarino ( Third round ) 27 . Philipp Kohlschreiber ( First round ) 28 . Damir Džumhur ( Third round )
29 . Richard Gasquet ( Third round ) 30 . Andrey Rublev ( Third round ) 31 . Pablo Cuevas ( Second round ) 32 . Mischa Zverev ( First round , retired ) Click on
the seed number of a player to go to their draw section . Qualifying ( edit ) Main article : 2018 Australian Open
</item 1>

<item 2>
2018 Australian Open – Men's Singles
2 Section 6 4.4. 3 Section 7 4.4. 4 Section 8 5 References Seeds ( edit ) 01 . Rafael Nadal ( Quarterfinals , retired ) 02 . Roger Federer ( Champion ) 03 .
Grigor Dimitrov ( Quarterfinals ) 04 . Alexander Zverev ( Third round ) 05 . Dominic Thiem ( Fourth round ) 06 . Marin Čilić ( Final ) 07 . David Goffin (
Second round ) 08 . Jack Sock ( First round ) 09 . Stan Wawrinka ( Second round ) 10 . Pablo Carreño Busta ( Fourth round ) 11 . Kevin Anderson ( First round )
12 . Juan Martín del Potro ( Third round ) 13 . Sam Querrey ( Second round ) 14 . Novak Djokovic ( Fourth round ) 15 . Jo - Wilfried Tsonga ( Third round ) 16 .
John Isner ( First round ) 17 .
</item 2>

<item 3>
2018 Australian Open – Men's Singles
) ) Roscoe Tanner ( 1977 ( Dec ) ) Vitas Gerulaitis ( 1978 ) Guillermo Vilas ( 1979 ) Guillermo Vilas ( 1980 ) Brian Teacher ( 1981 ) Johan Kriek ( 1982 ) Johan
Kriek ( 1983 ) Mats Wilander ( 1984 ) Mats Wilander ( 1985 ) Stefan Edberg ( 1986 ) Not Held ( 1987 ) Stefan Edberg ( 1988 ) Mats Wilander ( 1989 ) Ivan Lendl (
1990 ) Ivan Lendl ( 1991 ) Boris Becker ( 1992 ) Jim Courier ( 1993 ) Jim Courier ( 1994 ) Pete Sampras ( 1995 ) Andre Agassi ( 1996 ) Boris Becker ( 1997 )
Pete Sampras ( 1998 ) Petr Korda ( 1999 ) Yevgeny Kafelnikov ( 2000 ) Andre Agassi ( 2001 ) Andre Agassi ( 2002 ) Thomas Johansson ( 2003 ) Andre Agassi ( 2004
) Roger Federer ( 2005 )
</item 3>

<item 4>
Roger Federer defeated Marin Čilić to win the 2018 Australian Open men’s singles title. Coverage also highlighted Hyeon Chung’s rise from Milan to Melbourne and
his victory over Novak Djokovic. The excerpt includes related news citations and links to Australian Open men’s singles draws from the Open Era.
</item 4>

<item 5>
Roger Federer won the 2018 Australian Open, securing his sixth title there and eighth at Wimbledon—the first man to win six or more titles at two Grand Slam
events. He became the Open Era’s oldest men’s singles champion since Ken Rosewall in 1972, nearly 15 years after his first Slam title, and defended a major
title for the 10th time. Marin Čilić became the first Croatian Australian Open singles finalist. Rafael Nadal retained the world No.
</item 5>

<item 6>
2018 Australian Open – Men's Singles
2018 Australian Open -- men 's singles - wikipedia 2018 Australian Open -- men 's singles Jump to : navigation , search Men 's Singles 2018 Australian Open
Champion Roger Federer Runner - up Marin Čilić Final score 6 -- 2 , 6 -- 7 , 6 -- 3 , 3 -- 6 , 6 -- 1 Details Draw 128 ( 16 Q / 8 WC ) Seeds 32 Events Singles
men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2017 Australian Open 2019
→ Main article : 2018 Australian Open Roger Federer was the defending champion and successfully defended his title , defeating Marin Čilić in the final , 6 -- 2
, 6 -- 7 , 6 -- 3 , 3 -- 6 , 6 -- 1 . It was Federer 's 20th Grand Slam singles title and record - equalling sixth Australian Open men 's singles title ( tied
with Roy Emerson and Novak Djokovic ) .
</item 6>

<item 7>
2018 Australian Open – Men's Singles
Nadal retained the top ranking by reaching the quarterfinals . This was the first time since the 2008 Wimbledon Championships that two unseeded players ( Chung
Hyeon and Kyle Edmund ) reached the semifinals of the men 's singles event at a Grand Slam tournament , and the first time at the Australian Open since 1999 .
Chung became the first South Korean player to reach the quarterfinals and semifinals of a Grand Slam event . Djokovic 's fourth - round loss to Chung was his
first straight - sets loss at the Australian Open since 2007 . Contents ( hide ) 1 Seeds 2 Qualifying 3 Wildcards 4 Draw 4.1 Key 4.2 Finals 4.3 Top half 4.3. 1
Section 1 4.3. 2 Section 2 4.3. 3 Section 3 4.3. 4 Section 4 4.4 Bottom half 4.4. 1 Section 5 4.4. 2 Section 6 4.4. 3 Section 7 4.4.
</item 7>

<item 8>
2018 Australian Open – Men's Singles
1970 1971 1972 1973 1976 1977 Jan Dec 1978 1979 1980 1981 1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995 1997 1998 1999 2000 2001 2002 2003 2005
2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Women 's singles 1969 1970 1971 1972 1973 1976 1977 Jan Dec 1978 1979 1980 1981 1982 1984 1985 1986
1988 1989 1990 1991 1992 1993 1994 1995 1997 1998 1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012
</item 8>

<item 9>
Roger Federer won the 2018 Australian Open men’s singles title, having also won in 2017. The list names champions from 2003–2018, including Andre Agassi, Marat
Safin, Novak Djokovic, Rafael Nadal, and Stan Wawrinka. It also outlines 2018 ATP Tour events across Grand Slams, Masters 1000, 500, and 250 series, with
singles and doubles competitions.
</item 9>

<item 10>
The text lists Australian Open men’s singles champions from 1969 to 2005, despite its 2018 heading. Multiple champions include Ken Rosewall, John Newcombe,
Guillermo Vilas, Johan Kriek, Mats Wilander, Stefan Edberg, Ivan Lendl, Jim Courier, Pete Sampras, and Andre Agassi. The tournament was not held in 1986. The
list ends with Roger Federer’s 2004 title and omits later results.
</item 10>

<item 11>
Roger Federer won the 2018 Australian Open men’s singles title, defeating Marin Čilić in the final. Rafael Nadal retained the world No. 1 ranking by reaching
the quarterfinals, where he retired. Unseeded Chung Hyeon and Kyle Edmund reached the semifinals—the first pair of unseeded men to do so at a Grand Slam since
Wimbledon 2008. Chung became the first South Korean to reach a Grand Slam quarterfinal and semifinal, and
</item 11>

<item 12>
Roger Federer successfully defended his 2018 Australian Open men’s singles title, beating Marin Čilić in a five-set final, 6–2, 6–7, 6–3, 3–6, 6–1. The victory
earned Federer his 20th Grand Slam singles title and a record-equalling sixth Australian Open men’s title, matching Roy Emerson and Novak Djokovic. The draw
featured 128 players, including 16 qualifiers and
</item 12>

<item 13>
2018 Australian Open – Men's Singles
29 January 2018 . Retrieved 7 February 2018 . Jump up ^ `` Roger Federer beats Marin Cilic to win Australian Open 2018 men 's singles final -- as it happened ''
. Guardian . 28 January 2018 . Retrieved 7 February 2018 . Jump up ^ `` From Milan To Melbourne , Chung Keeps Surging '' . atpworldtour.com. 24 January 2018 .
Retrieved 24 January 2018 . Jump up ^ Ryan , Peter ( 2018 - 01 - 23 ) . `` Hyeon Chung takes South Korean tennis to the world '' . The Sydney Morning Herald .
Retrieved 2018 - 01 - 24 . Jump up ^ `` Five takeaways from Hyeon Chung 's Aussie Open win over Novak Djokovic '' . Tennis.com. 22 January 2018 . Retrieved 23
January 2018 . Australian Open ( Open Era ) singles drawsheets Men 's singles 1969 1970 1971 1972 1973 1976 1977 Jan
</item 13>

<item 14>
The page concerns the 2018 Australian Open men’s singles and links to men’s and women’s singles drawsheets from previous tournaments. It lists editions from
1905 onward, noting interruptions during World War I (1917) and World War II (1942–44), and distinguishes the Open era, which began in 1969.
</item 14>

<item 15>
2018 Australian Open – Men's Singles
1965 1966 1967 1968 Open era 1969 1970 1971 1972 1973 1976 1977 1977 1978 1979 1980 1981 1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995 1997 1998
1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Australian Open men 's singles champions ( 1969 ) Rod Laver ( 1970 )
Arthur Ashe ( 1971 ) Ken Rosewall ( 1972 ) Ken Rosewall ( 1973 ) John Newcombe ( 1974 ) Jimmy Connors ( 1975 ) John Newcombe ( 1976 ) Mark Edmondson ( 1977 (
Jan ) ) Roscoe Tanner ( 1977 ( Dec ) ) Vitas Gerulaitis (
</item 15>

<item 16>
Roger Federer defended his 2018 Australian Open men’s singles title, beating Marin Čilić 6–2, 6–7, 6–3, 3–6, 6–1 in the final. It was Federer’s 20th Grand Slam
singles title and record-equalling sixth Australian Open crown. Čilić became the first Croatian man to reach the final. Unseeded Hyeon Chung upset Novak
Djokovic and reached the
</item 16>

<item 17>
2018 Australian Open – Men's Singles
2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Australian Open men 's singles drawsheets Pre-Open era 1905 1906 1907 1908 1909 1910 1911 1912 1913
1914 1915 1916 -- 1918 ( WWI ) 1919 1920 1921 1922 1923 1924 1925 1926 1927 1928 1929 1930 1931 1932 1933 1934 1935 1936 1937 1938 1939 1940 1941 -- 1945 ( WWII
) 1946 1947 1948 1949 1950 1951 1952 1953 1954 1955 1956 1957 1958 1959 1960 1961 1962 1963 1964 1965 1966 1967 1968 Open era 1969 1970
</item 17>

<item 18>
2018 Australian Open – Men's Singles
2003 ) Andre Agassi ( 2004 ) Roger Federer ( 2005 ) Marat Safin ( 2006 ) Roger Federer ( 2007 ) Roger Federer ( 2008 ) Novak Djokovic ( 2009 ) Rafael Nadal (
2010 ) Roger Federer ( 2011 ) Novak Djokovic ( 2012 ) Novak Djokovic ( 2013 ) Novak Djokovic ( 2014 ) Stanislas Wawrinka ( 2015 ) Novak Djokovic ( 2016 ) Novak
Djokovic ( 2017 ) Roger Federer ( 2018 ) Roger Federer 2018 ATP World Tour `` 2017 2019 '' Grand Slam events Australian Open ( S , D , X ) French Open ( S , D ,
X ) Wimbledon ( S , D , X ) US Open ( S , D , X ) ATP World Tour Masters 1000 Indian Wells ( S , D ) Miami ( S , D ) Monte Carlo ( S , D ) Madrid ( S , D ) Rome
( S , D ) Montreal ( S , D ) Cincinnati ( S ,
</item 18>

<item 19>
2018 Australian Open – Men's Singles
5 29 R Gasquet 6 6 6 Q L Sonego 6 7 6 7 Q L Sonego R Haase 5 7 5 29 R Gasquet 5 WC S-w Kwon R Federer 6 7 6 J-L Struff 6 6 6 J-L Struff 6 A Bedene R Federer 6 6
7 R Federer 6 6 6 References ( edit ) General Draw Specific Jump up ^ `` Roger Federer wins sixth Australian Open and 20th Grand Slam title '' . BBC Sport. 28
January 2018 . Retrieved 7 February 2018 . Jump up ^ `` Federer wins record 20th Grand Slam title with five - set win over Cilic '' . tennis.com. 28 January
2018 . Retrieved 28 January 2018 . Jump up ^ `` Roger Federer wins Australian Open and 20th major after beating Marin Cilic '' . CNN.com. 29 January 2018 .
Retrieved 7 February 2018 .
</item 19>

<item 20>
2018 Australian Open – Men's Singles
With the win , Federer became the first male player to win at least six titles at two Grand Slam tournaments ( six at the Australian Open and eight at Wimbledon
) . Federer became the oldest man to win a Grand Slam singles title in the Open era since Ken Rosewall in 1972 . The time span between Federer 's first Grand
slam glory at Wimbledon and this latest , almost 15 years , is an Open era record in the men 's singles field . This was also the 10th time that Federer has
defended a Grand Slam title , with the previous time being at the 2008 US Open . Čilić became the first Croatian player to reach a singles final at the
Australian Open . Federer and Rafael Nadal were in contention for the ATP no . 1 singles ranking at the start of the tournament . Nadal retained the top ranking
by reaching the quarterfinals .
</item 20>
=== END ITEM id=70f6e437ee8c4659 ===

=== ITEM id=a13db447a47ef192 ===
Gold sentences and facts:
Sentence 0: Javier Alberto Frana (born 25 December 1966) is a former tennis player from Argentina and current tennis commentator for ESPN Latin America.
  Fact 0.0: Javier Alberto Frana was born on 25 December 1966.
  Fact 0.1: Javier Alberto Frana is a former tennis player.
  Fact 0.2: Javier Alberto Frana is from Argentina.
  Fact 0.3: Javier Alberto Frana is a current tennis commentator.
  Fact 0.4: Javier Alberto Frana is a tennis commentator for ESPN Latin America.
Sentence 1: Thomaz Koch (born May 11, 1945 in Porto Alegre), is a left-handed former tennis player from Brazil, who was a quarter-finalist at the French Open, Wimbledon and the U.S. National Championships.
  Fact 1.0: Thomaz Koch was born on May 11, 1945.
  Fact 1.1: Thomaz Koch was born in Porto Alegre.
  Fact 1.2: Thomaz Koch is a left-handed former tennis player.
  Fact 1.3: Thomaz Koch is from Brazil.
  Fact 1.4: Thomaz Koch was a quarter-finalist at the French Open.
  Fact 1.5: Thomaz Koch was a quarter-finalist at Wimbledon.
  Fact 1.6: Thomaz Koch was a quarter-finalist at the U.S. National Championships.

Retrieved items:
<item 1>
1993 ATP Buenos Aires – Doubles
Pablo Albano and Javier Frana were the defending champions, but lost in the quarterfinals this year.
</item 1>

<item 2>
Andre Thysse
super middleweight to 175 lb , i.e. light heavyweight.
</item 2>

<item 3>
Luke Zachrich
Luke Zachrich (born October 1, 1981) is an American mixed martial artist and former professional boxer who formerly competed in the Middleweight division of the
Ultimate Fighting Championship A professional mixed martial arts competitor since 2006, Zachrich was a member of Team Forrest on the seventh season of The
Ultimate Fighter, and has also fought for King of the Cage, Xtreme Fighting Organization, Bellator, and Ultimate Victory Challenge, the latter of which he was
the inaugural Middleweight Champion.
</item 3>

<item 4>
Ulrich Walter
Prof. Dr. Ulrich Hans Walter (born February 9, 1954) is a German physicist/engineer and a former DFVLR astronaut.
</item 4>

<item 5>
Graph query row:
person: Thomaz Koch
occupation: former tennis player
relationship: BORN_IN
related_entity: Porto Alegre
</item 5>

<item 6>
Paulo Borrachinha
Paulo Henrique Costa (born April 21, 1991), better known as Paulo Borrachinha, is a Brazilian mixed martial artist currently competing in the Middleweight
division of the Ultimate Fighting Championship.

 In the day August 3 of 2017, Borracinha and the Clube Atlético Mineiro officialized institutional partnership.

 The agreement did not create a bond between the club and the athlete.

 The agreement allows the use of the athletic shield of Atlético in the training uniforms of the fighter, within the possibilities of his contract with the UFC.
</item 6>

<item 7>
Adam František Kollár
Adam František Kollár de Keresztén (German: "Adam Franz Kollar von Keresztén" , Hungarian: "kereszténi Kollár Ádám Ferenc" ; 1718–1783) was a Slovak jurist,
Imperial-Royal Court Councilor and Chief Imperial-Royal Librarian, a member of Natio Hungarica in the Kingdom of Hungary, a historian, ethnologist, an
influential advocate of Empress Maria Theresa's Enlightened and centralist policies.

 His advancement of Maria Theresa's status in the Kingdom of Hungary as its apostolic ruler in 1772 was used as an argument in support of the subsequent
Habsburg annexations of Galicia and Dalmatia.

 Kollár is also credited with coining the term "ethnology" and providing its first definition in 1783.

 Some authors see him as one of the earliest pro-Slovak, pro-Slavic, and pan-Slavic activists in the Habsburg Monarchy.
</item 7>

<item 8>
Kevin Mayer
Kevin Mayer (] , ] or ] , born 10 February 1992) is a French athlete specializing in combined events.

 A native of Drôme in southeast France, Mayer excelled in combined events from a young age; highlights from his youth career include winning gold medals in the
octathlon at the 2009 World Youth Championships and in the decathlon at the 2010 World Junior Championships and at the 2011 European Athletics Junior
Championships, establishing a new national junior record at the latter.
</item 8>

<item 9>
1993 Movistar Open – Singles
Javier Frana defeated Emilio Sánchez 7–5, 3–6, 6–3 to win the 1993 Movistar Open singles competition.
</item 9>

<item 10>
Franz Josef Och
Franz Josef Och (November 2, 1971) is a German computer scientist.

 He is currently working at Grail (an Illumina company) as Head of Data Science.

 Prior to this he was Chief Data Scientist at Human Longevity Inc., and earlier worked for Google as a Distinguished Research Scientist and head of machine
translation based at Google's Mountain View, California, headquarters south of San Francisco.
</item 10>

<item 11>
1996 Abierto Mexicano de Tenis – Doubles
Javier Frana and Leonardo Lavalle were the defending champions but lost in the first round to Luis Lobo and Javier Sánchez.
</item 11>

<item 12>
1996 IPB Czech Indoor – Doubles
Jonas Björkman and Javier Frana was the defending champions but did not compete that year.
</item 12>

<item 13>
1995 Nottingham Open – Singles
Javier Frana defeated Todd Woodbridge 7–6, 6–3 in the final to secure the title.
</item 13>

<item 14>
1994 Movistar Open – Singles
Javier Frana was the defending champion but lost in the quarterfinals to Alberto Berasategui.
</item 14>

<item 15>
Javier Frana
Javier Alberto Frana (born 25 December 1966) is a former tennis player from Argentina and current tennis commentator for ESPN Latin America.
</item 15>

<item 16>
1996 Nottingham Open – Singles
Javier Frana was the defending champion but lost in the first round to Marc-Kevin Goellner.
</item 16>

<item 17>
Thomaz Koch
Thomaz Koch (born May 11, 1945 in Porto Alegre), is a left-handed former tennis player from Brazil, who was a quarter-finalist at the French Open, Wimbledon and
the U.S. National Championships.
</item 17>

<item 18>
Graph query row:
person: Javier Alberto Frana
occupation: ['former tennis player', 'current tennis commentator']
relationship: MEMBER_OF
related_entity: ESPN Latin America
</item 18>

<item 19>
Laurent Manrique
Laurent Manrique (born March 30, 1966) is a French restaurateur and Michelin-starred chef.

 Currently overseeing projects in New York and San Francisco, Laurent has extensive professional experience in both locales.

 He was the Corporate Executive Chef of Aqua, an upscale seafood restaurant in San Francisco, where he earned 2 Michelin stars in 2006, the first time Michelin
came to the San Francisco Bay Area, and again in 2007 and 2008.

 Upon his departure in 2009, the restaurant lost its Michelin status.

 For several years, he has overseen the Cafe de la Presse, located on the corner of Bush Street and Grant Avenue, as well as two wine bars: Blanc et Rouge and
Rouge and Blanc.

 In New York, he recently opened Millesime, a seafood brasserie in the Carlton Hotel.
</item 19>

<item 20>
Johannes Grenzfurthner
Johannes Grenzfurthner (] ; born 1975 in Vienna) is an award-winning Austrian artist, filmmaker, writer, actor, curator, theatre director and lecturer.

 He is known as the founder, conceptualist and artistic director of monochrom, an international art and theory group.

 Most of his artworks are labelled "monochrom".
</item 20>
=== END ITEM id=a13db447a47ef192 ===
