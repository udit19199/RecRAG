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

=== ITEM id=b924917d69df1e85 ===
Gold sentences and facts:
Sentence 0: The story in the book takes place in Tulsa , Oklahoma , in 1965 , but this is never explicitly stated in the book .
  Fact 0.0: The story in the book takes place in Tulsa, Oklahoma.
  Fact 0.1: The story in the book takes place in 1965.
  Fact 0.2: The book never explicitly states that the story takes place in 1965.

Retrieved items:
<item 1>
The Outsiders (novel)
, a non-profit organization . About Wikipedia
</item 1>

<item 2>
The Outsiders (novel)
Ponyboy returns to school , but his grades drop . Although he is failing English , his teacher , Mr. Syme , says he will pass him if he writes a decent theme .
In the copy of Gone with the Wind that Johnny gave him before dying , Ponyboy finds a note from Johnny describing how he will die proudly after saving the kids
from the fire . Johnny also urges Ponyboy to `` stay gold '' . Ponyboy decides to write his English assignment about the recent events , and begins his essay
with the opening line of the novel : `` When I stepped out into the bright sunlight from the darkness of the movie house , I had only two things on my mind :
Paul Newman and a ride home ... '' Major Characters Greasers Ponyboy Curtis : Narrator and the youngest Curtis brother , 14 years old , who gets good grades and
runs track . Sodapop Curtis : The middle Curtis brother , 16 years old , a high school dropout who works at a gas station . Darrel `` Darry '' Curtis : The
oldest of the Curtis brothers , 20 years old , who has been caring for his brothers since their parents died in a car crash .
</item 2>

<item 3>
The Outsiders (novel)
Rowling ( 2005 ) Harry Potter and the Half - Blood Prince by J.K. Rowling ( 2006 ) Retrieved from ``
https://en.wikipedia.org/w/index.php?title=The_Outsiders_(novel)&oldid=837955086 '' Categories : 1967 American novels American young adult novels American
novels adapted into films American novels adapted into plays Coming - of - age fiction Debut novels 1965 in fiction American bildungsromans Culture of Tulsa ,
Oklahoma BILBY Award - winning works Viking Press books Novels set in Tulsa , Oklahoma Hidden categories : Wikipedia pages semi-protected against vandalism
Pages to import images to Wikidata Talk View source Contents About Wikipedia Deutsch Español Italiano עברית Português Русский Simple English Suomi Svenska Edit
links This page was last edited on 24 April 2018 , at 01 : 23 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms
may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a
non-profit organization .
</item 3>

<item 4>
The Outsiders (novel)
After some heated talk , Ponyboy spits at the Socs , prompting them to try to drown him in a nearby fountain , but Johnny stabs Bob , killing him and dispersing
the Socs . Terrified of what to do next , Ponyboy and Johnny rush to find Dally , who gives them money and a loaded gun , directing them to hide in an abandoned
church in Windrixville . During their stay there , Pony cuts and dyes his hair as a disguise , reads Gone with the Wind to Johnny , and , upon viewing a
beautiful sunrise , recites the poem `` Nothing Gold Can Stay '' by Robert Frost . Days later , Dally comes to check on them , revealing that violence between
the greasers and Socs has escalated since Bob 's death into all - out city - wide warfare , with Cherry acting out of guilt as a spy for the greasers . Johnny
decides to turn himself in and Dally agrees to take the boys back home . As they attempt to leave , they notice the church has caught fire and several local
schoolchildren have become trapped inside .
</item 4>

<item 5>
The Outsiders (novel)
Jump up ^ Cummings , Siena ( 2017 ) . `` ( www.standard.net/TX/2017/09/24/After-50-years-Outsiders After 50 years , ' Outsiders ' continues to ' stay gold ' ) .
'' Standard - Examiner . Ogden Publishing Corporation . Bibliography Hinton , S.E. ( 1997 ) . The Outsiders . New York : SPEAK . ISBN 9780140385724 . External
links S.E. Hinton 's Website `` ' The Outsiders ' : 40 Years Later '' By Dale Peck The New York Times September 23 , 2007 S.E. Hinton Books The Outsiders Rumble
Fish That Was Then , This Is Now Tex Taming the Star Runner Hawkes Harbor Some of Tim 's Stories Big David , Little David The Puppy Sister Books I Love Best
Yearly : Older Readers Award The Secret Diary of Adrian Mole , Aged 133⁄4 by Sue Townsend ( 1990 ) The Outsiders by S.E. Hinton ( 1991 ) Where 's Wally ?
</item 5>

<item 6>
The Outsiders (novel)
He is the unofficial leader of the gang . Johnny Cade : Ponyboy 's best friend , 16 years old , who is extremely quiet and lives with his alcoholic and abusive
mother and father . Dallas `` Dally '' Winston : The roughest of the greasers , who lived on the streets of New York City for three years . Keith `` Two - Bit
'' Mathews : A wise - cracking kleptomaniac . Steve Randle : Sodapop 's best friend since grade school . Timothy `` Tim '' Shepard : Leader of another greaser
gang : an organized downtown one . Sandy : Sodapop 's girlfriend . Socs Sherri `` Cherry '' Valance : Bob 's girlfriend , attends the same high school as
Ponyboy . Robert `` Bob '' Sheldon : Cherry 's boyfriend who is stabbed and killed by Johnny . Randy Adderson : A friend of Bob 's and Marcia 's boyfriend .
Marcia : Cherry 's best friend and Randy 's girlfriend . David : A member of Bob and Randy 's gang who attempted to drown Ponyboy in the fountain .
</item 6>

<item 7>
The Outsiders (novel)
The next night , Ponyboy and two greaser friends , the hardened Dally and the quiet Johnny , meet Cherry and Marcia , a pair of Soc girls , at a drive - in
movie theater . Cherry spurns Dally 's rude advances , but Ponyboy ends up speaking civilly with Cherry , emotionally connecting with a Soc for the first time
in his life . Afterward , Ponyboy , Johnny , and their wisecracking friend Two - Bit begin to walk Cherry and Marcia home , when they are stopped by Cherry 's
boyfriend Bob , who badly beat up Johnny a few months back . Bob and the greasers exchange taunts , but Cherry prevents a fight by willingly leaving with Bob .
Ponyboy gets home at two in the morning , enraging Darry until he suddenly slaps Ponyboy . Ponyboy runs out the door and meets up with Johnny , expressing his
anger at Darry 's increasing coldness in the wake of his parents ' recent deaths in a car crash . Ponyboy and Johnny wander into a park , where Bob and four
other Socs surround them .
</item 7>

<item 8>
Stranger Things
Hopper goes home to a cabin in the woods , where Eleven accuses him of being late . 10 `` Chapter Two : Trick or Treat , Freak '' The Duffer Brothers The Duffer
Brothers October 27 , 2017 ( 2017 - 10 - 27 ) In a flashback , Eleven awakens in the Upside Down middle school , having just destroyed the monster at the end of
the first season . After escaping the Upside Down , she goes to Mike 's house . To avoid government agents , she hides in the woods . In the present , Eleven
asks to go trick - or - treating , but Hopper says it 's too risky . Hopper learns the blight has spread to pumpkin patches all over town . Nancy wants to tell
Barb 's parents about her death , but Steve insists it 's too dangerous . At a Halloween party that evening , Nancy gets drunk and tells Steve she does n't love
him . Angered , Steve leaves , and asks Jonathan to take her home . Mike , Will , Dustin , Lucas , and Max go trick - or - treating . Will has a vision of a
shadowy monster from the Upside Down trying to catch him .
</item 8>

<item 9>
The Outsiders (novel)
On their way home , Pony spots Cherry and they talk . Cherry says she is unwilling to visit Johnny in the hospital because he killed her boyfriend . Pony calls
her a traitor , but after explaining herself , they end on good terms . After escaping the hospital , Dally shows up just in time for the rumble . The greasers
win the brutal fight . Afterward , Pony and Dally hurry back to the hospital to see Johnny , but he dies moments later and a maniacal Dally runs out of the room
. Pony returns home that night feeling confused and disoriented . Dally calls the house to say that he has robbed a store and is running from the police . The
greasers find Dally deliberately pointing an unloaded gun at the police , causing them to shoot and kill him . Overwhelmed , Ponyboy faints and is sick in bed
for several days due to the resulting concussion . When the hearing finally comes , the judge frees Ponyboy from responsibility for Bob 's death and allows Pony
to remain at home with Darry and Soda . Ponyboy returns to school , but his grades drop .
</item 9>

<item 10>
The Outsiders (novel)
Paul Holden : A former friend of Darry 's . Other Characters Jerry Wood : The schoolteacher responsible for the children who were in the seemingly abandoned
church . Mr. Syme : Ponyboy 's English teacher who assigns him a theme to write that becomes the story of the novel itself . Controversy The Outsiders was a
controversial book at the time of its publication ; it is still currently challenged and debated . It was ranked # 38 on the American Library Association 's Top
100 Most Frequently Challenged Books of 1990 -- 1999 . This book has been banned from some schools and libraries because of the portrayal of gang violence ,
underage smoking and drinking , strong language / slang , and family dysfunction . However , in many U.S. schools , the book is part of the English curriculum
at the middle - or high - school level . See also The Outsiders House Museum References Jump up ^ Hinton , S.E. ( 2005 ) ( 1977 ) . `` speaking with S.E. Hinton
'' . The Outsiders . Speak / Penguin Putnam . p. 162 .
</item 10>

<item 11>
Where the Red Fern Grows
On the way back home , he spends the night in Robber 's Cave in the Sparrow Hawk Mountains . There he builds a fire and plays with the puppies . While trying to
sleep , he hears a noise that he realizes is the cry of a mountain lion . In the morning , he continues on . He comes to a sycamore tree and sees the names Dan
and Ann carved inside a heart in the bark and decides to name the puppies Old Dan and Little Ann . To train Old Dan and Little Ann , Billy traps a raccoon with
the help of his grandfather and uses its pelt to teach them to hunt . During their training , their personalities become apparent : Old Dan is brave and strong
, while Little Ann is very intelligent . Both are very loyal to each other and to Billy . On the first night of hunting season , Billy takes Old Dan and Little
Ann out for their first hunt . He promises them that if they tree a raccoon , he will do the rest . They tree one in a large sycamore , which Billy had
previously nicknamed `` The Big Tree '' .
</item 11>

<item 12>
Orc (Middle-earth)
We had many of these half - orcs to deal with at Helm 's Deep . It seems plain now that that Southerner was a spy of Saruman 's ; but whether he was working
with the Black Riders , or for Saruman alone , I do not know . It is difficult with these evil folk to know when they are in league , and when they are cheating
one another . In the ' Scouring of the Shire ' , there is further mention of the half - orcs under Sharkey 's control , and they are described as men having
squinty ( or slanty ) eyes and sallow complexion ( a description used to describe the Southerner , Saruman 's spy in The Fellowship of the Ring , as well as
some of the orcs in The Two Towers ) . Which seems to suggest that they look mostly human but share some of the features of the orcs . they were disturbed to
see half a dozen large ill - favoured Men lounging against the inn - wall ; they were squint - eyed and sallow - faced . ' Like that friend of Bill Ferny 's at
Bree , ' said Sam . '
</item 12>

<item 13>
The Outsiders (novel)
The Outsiders . Speak / Penguin Putnam . p. 162 . ISBN 0 - 14 - 038572 - X . ^ Jump up to : Frequently Asked Questions at sehinton.com Jump up ^ Hinton 1967 ,
p. 180 . Jump up ^ Fallon , Claire ( 2017 ) . `` 50 Years After ' The Outsiders , ' S.E. Hinton Is Sure The Characters Are n't Gay '' . The Huffington Post .
HuffPost News ( Oath Inc . ) . Jump up ^ `` 100 most frequently challenged books : 1990 -- 1999 American Library Association '' . Ala.org . Retrieved 2012 - 07
- 24 . Jump up ^ `` Banned Books Awareness : The Outsiders Banned Books Awareness '' . World.edu. 2011 - 05 - 08 . Retrieved 2012 - 07 - 24 . Jump up ^ Cummings
, Siena ( 2017 ) .
</item 13>

<item 14>
Homestead Acts
Wheeler Outlaws Billy the Kid Black Bart `` Curly Bill '' Brocius Butch Cassidy Billy Clanton Ike Clanton Bill Dalton Bill Doolin John Wesley Hardin Johnny
Ringo Jesse James Tom Ketchum Frank McLaury Tom McLaury Joaquin Murrieta Cochise County Cowboys Belle Starr Soapy Smith Sundance Kid Cole Younger Soldiers and
scouts Frederick Russell Burnham Kit Carson `` Buffalo Bill '' Cody Texas Jack Omohundro James C. Cooney George Crook George Armstrong Custer Samuel P.
Heintzelman Tom Horn Calamity Jane Luther Kelly Ranald S. Mackenzie Charley Reynolds Philip Sheridan Al Sieber Others John Jacob Astor William H. Boring
Jonathan R. Davis George Flavel C.S. Fly John Joel Glanton George E. Goodfellow Doc Holliday Seth Kinman Nat Love Sylvester Mowry Emperor Norton Annie Oakley
Thomas William Sweeny Jack Swilling Native Americans Apache Arapaho Arikara Assiniboine ( Nakota ) Blackfoot Cahuilla Cayuse Cheyenne Chinook Chippewa ( Ojibwe
) Caddo Cocopah Comanche Crow Dakota Five Civilized Tribes Hidatsa
</item 14>

<item 15>
Diary of a Wimpy Kid: The Getaway
They each wear some of the clothes in there ; they first head to the clubhouse , and then the putting green for golf . However , they are spotted by a security
guard , who escorts them out of the green . A family had reported them for wearing their missing clothes . They attempted a failed getaway with a golf cart ,
and are ultimately sent back to the hotel to return the clothes . They were also ejected from the hotel for theft , so they were forced to stay overnight at the
airport hotel . The next day , Susan refuses to leave the resort to leave on a high note . So they sneak in . They skip the pool and then find Rodrick 's
girlfriend with a man named Rodrigo . They go back to the beach , and scavenge for food by distracting others and then eating their food . They go to take one
more photo , but are spotted by the family who they took clothes from . The Heffleys try to escape the resort . Greg heads for the beach and windsurfs away . He
gets stuck in the dolphin swimming area , but is chased back to shore by security .
</item 15>

<item 16>
The Outsiders (novel)
The Outsiders ( novel ) - wikipedia The Outsiders ( novel ) Jump to : navigation , search The Outsiders First hardcover edition , 1967 Author S.E. Hinton Cover
artist Robert Hunt Country United States Language English Genre Young adult fiction Publisher Viking Press , Dell Publishing Publication date April 24 , 1967
Media type Print ( hardcover , paperback ) , Audiobook Pages 192 ISBN 0 - 670 - 53257 - 6 OCLC 64396432 Followed by That Was Then , This Is Now The Outsiders is
a coming - of - age novel by S.E. Hinton , first published in 1967 by Viking Press . Hinton was 15 when she started writing the novel , but did most of the work
when she was 16 and a junior in high school . Hinton was 18 when the book was published . The book details the conflict between two rival gangs divided by their
socioeconomic status : the working - class `` greasers '' and the upper - class `` Socs '' ( pronounced / ˈsoʊʃɪz / -- short for Socials ) .
</item 16>

<item 17>
Blue Bloods (season 5)
Garrett becomes annoyed when he thinks Frank is favoring Gormley . Ultimately , Spanky is arrested while trying to fly to the UK . Garrett realizes that Gormley
was right to treat Spanky 's actions as terrorism , and apologizes by asking him to be a speaker at an upcoming lecture series . 101 12 `` Home Sweet Home ''
Robert Harmon Bryan Goluboff January 16 , 2015 ( 2015 - 01 - 16 ) 512 12.61 Jamie and Eddie encounter on the street a homeless 12 - year - old boy , who flees
from them . When they catch him ; his name is T.J. His mother in Baltimore got in trouble with drugs and sent him to be with his aunt in New York . His aunt is
a homeless addict and has been missing for three days . T.J. is certain that his aunt was killed by her boyfriend . Danny and Maria follow up , and find that
the boyfriend has an alibi . T.J. is moved to a temporary Children 's Services home , where Jamie and Eddie see him reading to the younger children there and
acting like a big brother .
</item 17>

<item 18>
The Outsiders (novel)
The greasers run inside the burning church to save the children , but Ponyboy is rendered unconscious by the fumes . At the hospital he discovers that he and
Dally are not badly injured , but a piece of the church roof fell on Johnny and broke his back . Sodapop and Darry come to the hospital ; Darry breaks down and
cries . Ponyboy then realizes that Darry cares about him , and is only hard on Ponyboy because he loves him and cares about his future . The following morning
the newspapers declare Pony and Johnny heroes , but Johnny will be charged with manslaughter for Bob 's death . Two - Bit tells them that the greaser -- Soc
rivalry is to be settled in a final rumble . Ponyboy and Two - Bit are approached by a Soc named Randy , Bob 's best friend , who expresses remorse for his
involvement in the gang war , lacks confidence about the rumble ending the feud , and says he will not participate . Later , Ponyboy visits Johnny at the
hospital , where he is in critical condition . On their way home , Pony spots Cherry and they talk .
</item 18>

<item 19>
The Outsiders (novel)
The story is told in first - person perspective by teenaged protagonist Ponyboy Curtis . The story in the book takes place in Tulsa , Oklahoma , in 1965 , but
this is never explicitly stated in the book . A film adaptation was produced in 1983 , and a little - known short - lived television series appeared in 1990 ,
picking up where the movie left off . A stage adaptation was written by Christopher Sergel and published in 1990 . Contents ( hide ) 1 Plot summary 2 Major
characters 2.1 Greasers 2.2 Socs 2.3 Other characters 3 Controversy 4 See also 5 References 6 Bibliography 7 External links Plot summary Ponyboy Curtis , a
teenaged member of a loose gang of `` greasers '' , is leaving a movie theater when he is jumped by `` Socs '' , the greasers ' rival gang . Several greasers ,
including Ponyboy 's two older brothers -- the paternal Darry and the popular Sodapop -- come to his rescue .
</item 19>

<item 20>
Homestead Acts
Kirby Larson 's young adult novel , Hattie Big Sky , explores one woman 's attempts to `` improve '' on her family 's homestead before the deadline to retain
her rights . The Rodgers and Hammerstein musical Oklahoma is based in the Oklahoma land rush . The 1962 Elvis Presley musical film , Follow That Dream , adapted
from Pioneer , Go Home ! ( 1959 ) , features a family that homesteads in Florida . The movie Far and Away , starring Tom Cruise and Nicole Kidman , centers on
the main characters ' struggle to `` obtain their 160 acres . '' The miniseries Centennial , depicts the homestead development of an eastern Colorado town . The
1953 movie Shane depicts some early homesteaders in Wyoming opposed by a cattle baron who harasses , threatens and terrorizes them , calling them `` pig farmers
, '' `` sod busters , '' `` squatters '' and other taunts and insults . When the rancher gets violent , the homesteaders are divided over whether to leave or to
hold onto their claims . A drifter working on one of the homesteads reluctantly tries to take action .
</item 20>
=== END ITEM id=b924917d69df1e85 ===

=== ITEM id=5650be17572b85f5 ===
Gold sentences and facts:
Sentence 0: The Long–Allen Bridge is a truss bridge in Shreveport, Louisiana, named for Louisiana governors Huey Long and Oscar K. Allen.
  Fact 0.0: The Long–Allen Bridge is a truss bridge.
  Fact 0.1: The Long–Allen Bridge is in Shreveport, Louisiana.
  Fact 0.2: The Long–Allen Bridge is named for Louisiana governor Huey Long.
  Fact 0.3: The Long–Allen Bridge is named for Louisiana governor Oscar K. Allen.
Sentence 1:  Opened in 1933, it carries U.S. Route 80 across the Red River.
  Fact 1.0: The Long–Allen Bridge opened in 1933.
  Fact 1.1: The Long–Allen Bridge carries U.S. Route 80 across the Red River.
Sentence 2: U.S. Route 80 (US 80) is an east–west United States Numbered Highway, much of which was once part of the early auto trail known as the Dixie Overland Highway.
  Fact 2.0: U.S. Route 80 (US 80) is an east–west United States Numbered Highway.
  Fact 2.1: Much of U.S. Route 80 was once part of the early auto trail known as the Dixie Overland Highway.
Sentence 3:  The highway's eastern terminus is in Tybee Island, Georgia, at the intersection of Butler Avenue, Inlet Avenue, and Tybrisa Street, near the Atlantic Ocean.
  Fact 3.0: The eastern terminus of U.S. Route 80 is in Tybee Island, Georgia.
  Fact 3.1: The eastern terminus of U.S. Route 80 is at the intersection of Butler Avenue, Inlet Avenue, and Tybrisa Street.
  Fact 3.2: The eastern terminus of U.S. Route 80 is near the Atlantic Ocean.

Retrieved items:
<item 1>
U.S. Route 80
U.S. Route 80 (US 80) is an east–west United States Numbered Highway, much of which was once part of the early auto trail known as the Dixie Overland Highway.

 As the "0" in the route number indicates, it was originally a cross-country route, from the Pacific Ocean to the Atlantic Ocean.

 However, the entire segment west of Dallas, Texas, has been decommissioned in favor of various Interstate Highways and state highways.

 Currently, the highway's western terminus is at an interchange with Interstate 30 (I-30) on the Dallas–Mesquite, Texas city line.

 The highway's eastern terminus is in Tybee Island, Georgia, at the intersection of Butler Avenue, Inlet Avenue, and Tybrisa Street, near the Atlantic Ocean.
</item 1>

<item 2>
Newark Bay
Newark Bay is a tidal bay at the confluence of the Passaic and Hackensack Rivers in northeastern New Jersey.

 It is home to the Port Newark-Elizabeth Marine Terminal, the largest container shipping facility in Port of New York and New Jersey, the third largest and one
of the busiest in the United States.

 An estuary, it is periodically dredged to accommodate ocean-going ships.
</item 2>

<item 3>
New York State Route 108
New York State Route 108 (NY 108) is a 1.72 mi north–south state highway located on the Suffolk County side of the Suffolk–Nassau county line on Long Island,
New York, in the United States.

 It is a spur route connecting NY 25A in Cold Spring Harbor to the Cold Spring Harbor station on the Long Island Rail Road's Port Jefferson Branch via Harbor
Road.

 Harbor Road terminates at an intersection with Woodbury Road, on the Nassau County line, which carries County Route 11 to the east and unsigned County Route 12
to the west.

 NY 108, assigned in the early 1930s, is the shortest state highway on Long Island.
</item 3>

<item 4>
Grand Central Parkway
The Grand Central Parkway (GCP) is a 14.61-mile (23.51 km) long parkway that stretches from the Triborough Bridge in New York City to Nassau County on Long
Island.

 At the Queens–Nassau border, it becomes the Northern State Parkway, which runs across the northern part of Long Island through Nassau County and into Suffolk
County, where it ends in Hauppauge.

 The westernmost stretch (from the Triborough Bridge to exit 4) also carries a short stretch of Interstate 278 (I-278).

 The parkway runs through Queens and passes the Cross Island Parkway, Long Island Expressway, LaGuardia Airport and Citi Field, home of the New York Mets.

 The parkway is designated New York State Route 907M (NY 907M), an unsigned reference route.

 Despite its name, the Grand Central Parkway was not named after Grand Central Terminal.
</item 4>

<item 5>
Pennsylvania Route 145
Pennsylvania Route 145 (PA 145) is a 20.89 mi long north–south state highway in the Lehigh Valley area of eastern Pennsylvania.

 It connects Interstate 78 (I-78) and PA 309 in Lanark, Lehigh County to PA 248 in Weiders Crossing, Northampton County.

 PA 145 is the main north-south arterial into Allentown, the third-largest city in the state.

 The route enters the city on South 4th Street and follows multiple streets to downtown, where it follows the one-way pair of 6th Street northbound and 7th
Street southbound.

 North of Allentown in Whitehall Township, a seven-mile (11.2 km) portion of PA 145 is known as MacArthur Road, named in honor of General Douglas MacArthur.

 MacArthur Road is a divided highway; between U.S. Route 22 (US 22) and Eberhart Road, it is six lanes wide with a Jersey barrier and jughandles while the
remainder of the road a four-lane divided highway.

 MacArthur Road is the location of the main commercial center of the Lehigh Valley.
</item 5>

<item 6>
Pennsylvania Route 145
MacArthur Road is the location of the main commercial center of the Lehigh Valley.

 North of Eagle Point, PA 145 becomes a two-lane undivided road that parallels the Lehigh River, crossing the river into Northampton County at Treichlers.

 The route continues along the east bank of the river and passes through Walnutport before reaching its northern terminus.

 PA 145 is dedicated as the Battle of the Bulge Veterans Memorial Highway in honor of the veterans who fought in the Battle of the Bulge.
</item 6>

<item 7>
New York’s Erie Canal heritage includes Lock 52 (1849–53), canal buildings and archaeological sites; the 1836–42 Broad Street Aqueduct later became a road and
subway route. The 1905 song “Low Bridge” recalls mule-powered canal traffic. The 525-mile state canal system includes the Erie, Oswego, Cayuga–Seneca and
Champlain canals. The Genesee River and tributaries Black Creek and Oatka Creek drain western New
</item 7>

<item 8>
Long–Allen Bridge (Shreveport)
The Long–Allen Bridge is a truss bridge in Shreveport, Louisiana, named for Louisiana governors Huey Long and Oscar K. Allen.

 Opened in 1933, it carries U.S. Route 80 across the Red River.

 It is also known as the Texas Street Bridge.
</item 8>

<item 9>
Broad Street Bridge (Rochester, New York)
Erie Canal: Second Genesee Aqueduct, also known as the Broad Street Aqueduct or Broad Street Bridge, is a historic stone aqueduct located at Rochester in Monroe
County, New York.

 It was constructed in 1836-1842 and originally carried the Erie Canal over the Genesee River.

 The overall length of the aqueduct including the wings and abutments is 800 ft .

 The aqueduct is 70 ft wide and has massive parapets on either side.

 It is one of four major aqueducts in the mid-19th century Erie Canal system.

 In 1927, a roadbed was added to carry automobile traffic and named Broad Street.

 It also carried a part of the Rochester Subway.
</item 9>

<item 10>
The entries cover historic U.S. canals, waterways, water systems, and sites. Transport canals include Beaver–Erie (136 miles), Delaware (60), Whitewater (76),
and Susquehanna–Tidewater (43), plus interstate and regional routes; many declined with railroad competition. The Dismal Swamp Canal, opened in 1805 and closed
in 2016, served the Intracoastal Waterway; nearby park and refuge protect the swamp.
</item 10>

<item 11>
Rocky Creek Bridge No. 01089
Rocky Creek Bridge No. 01089, also known as Ben Jones Bridge, is a concrete highway bridge spanning Rocky Creek along the Pacific Ocean coast of the U.S. state
of Oregon.

 The bridge crosses a gorge near the creek's mouth, about 2 mi south of Depoe Bay in Lincoln County.

 Built in 1927, the bridge originally carried U.S. Route 101 (the Oregon Coast Highway) over the creek.

 After a stretch of the highway was relocated to make it straighter, the abandoned piece of the old highway became Otter Crest Loop Road, a bypass west of the
new highway.
</item 11>

<item 12>
Brunswick–Altamaha canal
The Brunswick–Altamaha Canal was a 12-mile-long canal built to connect the Altamaha River to the city of Brunswick, Georgia at the Turtle River to transport
goods from Brunswick's port to areas farther north and inland.

 It included locks on both ends of the canal.

 The canal was originally proposed in 1798 and after two failed charters (1826 and 1830), construction was started in 1836 by Thomas Butler King.

 The project was estimated to cost $450,000.

 The canal was finished and opened in 1854; however, by that time the canal was obsolete because of new railroads.

 The canal was closed by 1860.

 The Columbian mammoth was discovered during the construction of the canal.
</item 12>

<item 13>
Outer barrier
The outer barrier, also known as the Long Island and New York City barrier islands, refers to the string of barrier islands that divide the lagoons south of
Long Island, New York from the Atlantic Ocean.

 These islands include Coney Island, Long Beach Barrier Island, Island Park, Jones Beach Island, Fire Island and Westhampton Island.

 The outer barrier extends 75 mi along the South Shore of Long Island, from Rockaway Beach on the New York City/Nassau County border from Long Beach Barrier
Islands' western edge, to Suffolk County's east end of Shinnecock Bay.
</item 13>

<item 14>
Old Country Road
Old Country Road is a major east–west thoroughfare through central Nassau County and extending into western Suffolk County on Long Island, New York.

 It serves many of the major shopping centers in central Nassau County including Roosevelt Field Mall.

 The road also forms part of the border between the towns of Hempstead and North Hempstead.

 In Nassau County, Old Country Road is county-maintained as the unsigned County Route 25 (CR 25) west of Round Swamp Road.
</item 14>

<item 15>
Pennsylvania Canal (Delaware Division)
The Delaware Division of the Pennsylvania Canal, more commonly called the Delaware Canal, runs for 60 mi parallel to the right bank of the Delaware River from
the entry locks near the mouth of the Lehigh River and terminal end of the Lehigh Canal at Easton south to Bristol.

 At Easton, which today is the home of The National Canal Museum, the Delaware Canal also connected with the Morris Canal built to carry anthracite coal to
energy starved New Jersey industries.

 Later, with a crossing-lock constructed at New Hope, the New Hope 'outlet lock' (1847) connected by Cable Ferry to a feeder navigation/canal at Bull's Island
along the opposite shore from Lumberville, which ran over 22 mi south along the left bank through Trenton to Bordentown, the west end of the Delaware and
Raritan Canal (1834) to New York City via New Brunswick.

 as part of the solution to the United States' first energy crisis.
</item 15>

<item 16>
Ocean To Ocean Bridge
The Ocean To Ocean Bridge is a through truss bridge spanning the Colorado River in Yuma, Arizona.

 Built in 1915, it was the first highway crossing of the lower Colorado and is the earliest example of a through truss bridge in Arizona.

 It is also the only example of a Pennsylvania truss within Arizona.

 Originally the bridge carried the transcontinental Ocean-to-Ocean Highway and later carried its successor, US 80 until a new bridge was built to the west in
1956.

 Between 1988 and 2001, the bridge was closed to vehicular traffic and only traversable by pedestrians and bicyclists.

 After a major restoration, the bridge was rehabilitated and reopened to vehicular traffic in 2002, with a re-dedication by the Quechan nation and Yuma Crossing
National Heritage Area.
</item 16>

<item 17>
The Long–Allen (Texas Street) Bridge, opened in 1933, carries US 80 over the Red River in Shreveport. Yuma’s 1915 Ocean To Ocean Bridge, Arizona’s earliest
through-truss and only Pennsylvania-truss bridge, carried US 80; restored for vehicles in 2002, it spans the Colorado River. US 80 once crossed the country but
now runs Dallas–Tybee Island. Florida’s Spanish River Boulevard ends at SR A1A;
</item 17>

<item 18>
Low Bridge (song)
The popular song "Low Bridge, Everybody Down" was written in 1905 by Thomas S. Allen after Erie Canal barge traffic was converted from mule power to engine
power, raising the speed of traffic.

 Also known as "Fifteen Years on the Erie Canal", "Fifteen Miles on the Erie Canal", "Erie Canal Song", and "Mule Named Sal", the song memorializes the years
from 1825 to 1880 when the mule barges made boomtowns out of Utica, Rome, Syracuse, Rochester, and Buffalo, and transformed New York into the Empire State.

 The tune is sadly nostalgic.
</item 18>

<item 19>
Treasure Island Causeway
Treasure Island Causeway, part of County Road 150, is a series of three bridges (the outer ones fixed, the middle one a bascule drawbridge) crossing Boca Ciega
Bay between Treasure Island and St. Petersburg in Pinellas County, Florida.

 The bridge is owned and maintained by the City of Treasure Island, which used to charge all motorists $1.00 toll, until June, 2006, when the first span of the
bridge was reopened with no toll booth.

 Residents of two St. Petersburg waterfront communities (Causeway Isles and Yacht Club Estates) used to pay a $10 annual road tax to the City of Treasure Island
to help support road and median maintenance.

 That tax was eliminated in the spring of 2007.

 Treasure Island's ownership of the causeway in St. Petersburg was part of a land agreement entered into when these two cities were born: St. Petersburg's
founding fathers purchased the Municipal Beach on the shores of the neighboring Gulf of Mexico community, Treasure Island, outside its own city limits to ensure
that residents would have direct access to the Gulf of Mexico for generations to come.
</item 19>

<item 20>
Susquehanna and Tidewater Canal
The Susquehanna and Tidewater Canal between Wrightsville, Pennsylvania, and Havre de Grace, Maryland, at the head of Chesapeake Bay, provided an interstate
shipping alternative to 19th-century arks, rafts, and boats plying the difficult waters of the lower Susquehanna River.

 Built between 1836 and 1840, it ran 43 mi along the west bank of the river and rendered obsolete an older, shorter canal along the east bank.

 Of its total length, 30 mi were in Pennsylvania and 13 mi in Maryland.

 Though rivalry between Philadelphia, Pennsylvania, and Baltimore, Maryland, delayed its construction, the finished canal brought increased shipments of coal
and other raw materials to both cities from Pennsylvania's interior.

 Competition from railroads was a large factor in the canal's decline after 1855.

 Canal remnants, including a lock keeper's house, have been preserved in Maryland, and locks 12 and 15 have been preserved in Pennsylvania.
</item 20>
=== END ITEM id=5650be17572b85f5 ===

=== ITEM id=d224a3e6436e0b8c ===
Gold sentences and facts:
Sentence 0: Teide National Park (Spanish: "Parque nacional del Teide" , ] ) is a national park located in Tenerife (Canary Islands, Spain).
  Fact 0.0: The Spanish name of Teide National Park is 'Parque nacional del Teide'.
  Fact 0.1: Teide National Park is a national park.
  Fact 0.2: Teide National Park is located in Tenerife.
  Fact 0.3: Tenerife is in the Canary Islands, Spain.
Sentence 1: Garajonay National Park (Spanish: "Parque nacional de Garajonay" , ] ) is located in the center and north of the island of La Gomera, one of the Canary Islands (Spain).
  Fact 1.0: The Spanish name of Garajonay National Park is 'Parque nacional de Garajonay'.
  Fact 1.1: Garajonay National Park is located in the center of the island of La Gomera.
  Fact 1.2: Garajonay National Park is located in the north of the island of La Gomera.
  Fact 1.3: La Gomera is one of the Canary Islands in Spain.

Retrieved items:
<item 1>
Teide National Park
Teide National Park (Spanish: "Parque nacional del Teide" , ] ) is a national park located in Tenerife (Canary Islands, Spain).
</item 1>

<item 2>
Komodo National Park
Komodo National Park is a national park in Indonesia located within the Lesser Sunda Islands in the border region between the provinces of East Nusa Tenggara
and West Nusa Tenggara.

 The park includes the three larger islands Komodo, Padar and Rinca, and 26 smaller ones, with a total area of 1,733 km (603 km of it land).

 The national park was founded in 1980 to protect the Komodo dragon, the world's largest lizard.

 Later it was dedicated to protecting other species, including marine species.

 In 1991 the national park was declared a UNESCO World Heritage Site.
</item 2>

<item 3>
Great Smoky Mountains National Park
Great Smoky Mountains National Park is a United States National Park and UNESCO World Heritage Site that straddles the ridgeline of the Great Smoky Mountains,
part of the Blue Ridge Mountains, which are a division of the larger Appalachian Mountain chain.

 The border between Tennessee and North Carolina runs northeast to southwest through the centerline of the park.

 It is the most visited national park in the United States with over 11.3 million recreational visitors in 2016.

 On its route from Maine to Georgia, the Appalachian Trail also passes through the center of the park.

 The park was chartered by the United States Congress in 1934 and officially dedicated by President Franklin Delano Roosevelt in 1940.
</item 3>

<item 4>
Alpine National Park
The Alpine National Park is a national park located in the Central Highlands and Alpine regions of Victoria, Australia.

 The 646000 ha national park is located northeast of Melbourne.

 It is the largest National Park in Victoria, and covers much of the higher areas of the Great Dividing Range in Victoria, including Victoria's highest point,
Mount Bogong at 1986 m and the associated subalpine woodland and grassland of the Bogong High Plains.

 The park's north-eastern boundary is along the border with New South Wales, where it abuts the Kosciuszko National Park.

 On 7 November 2008 the Alpine National Park was added to the Australian National Heritage List as one of eleven areas constituting the Australian Alps National
Parks and Reserves.
</item 4>

<item 5>
Enagás
Enagás, S.A. (] , originally an initialism for Empresa Nacional del Gas) is a Spanish energy company and European TSO, which owns and operates the nation's gas
grid.

 The firm also owns four liquefied natural gas regasification terminals in the country, at Huelva, Barcelona, Cartagena and Gijon.

 In addition, it owns 50% of the plant BBG (Bilbao) and 100% of Gascan.

 The chairman of Enagás is Antonio Llardén Carratalá and his Chief Executive Officer is Marcelino Oreja Arburúa.

 The firm's headquarters are located in Madrid.

 Apart from Spain, Enagás has presence in Mexico, Perú, Chile, Sweden and in the Trans Adriatic Pipeline (TAP) European project.
</item 5>

<item 6>
Garajonay National Park
Garajonay National Park (Spanish: "Parque nacional de Garajonay" , ] ) is located in the center and north of the island of La Gomera, one of the Canary Islands
(Spain).

 It was declared a national park in 1981 and a World Heritage Site by UNESCO in 1986.

 It occupies 40 km (15 sq mi) and it extends into each of the six municipalities on the island.
</item 6>

<item 7>
Badiar National Park
Badiar National Park (French: "Parc National du Badiar" ) is a national park in Guinea, on the border with Senegal and contiguous with Senegal's much larger
Niokolo-Koba National Park.

 It was established on 30 May 1985 (by ordonnance N°124/PRG/85), partly in response to Senegal's concern about poaching in Niokolo-Koba National Park.

 Badiar is an International Union for Conservation of Nature Category II park.
</item 7>

<item 8>
Training centre for release of the Atma-energy
Training centre for release of the Atma-energy (German: "Trainingszentrum zur Freisetzung der Atmaenergie"), also known as "Atman Foundation", was a new
religious movement active mainly on the island of Tenerife and in Germany.

 This sect was originally a splinter group of the Brahma Kumaris and is known for a police and media scare in which an alleged attempt to commit ritual suicide
took place in Teide National Park in Tenerife.

 The group believed in the end of the world but according to the religious studies scholar Georg Schmid and the sociologist Massimo Introvigne had no intention
of collective suicide.
</item 8>

<item 9>
Golf La Moraleja
Golf La Moraleja is one of Spain’s most important clubs.

 It is the largest Spanish golf club for its number of its holes and the largest in Europe located in a metropolitan area.

 Founded in 1973, it currently has four 18-hole golf courses, all rated par 72, designed by Jack Nicklaus.

 It also contains a 9-hole short course, 8 tennis courts, 12 paddle tennis courts, 2 squash courts, one covered and three open-air swimming pools, a gym and a
spa.

 Added to these are two clubhouses, a children’s chalet and a tennis clubhouse (on 1 and 2 courses), plus a prebuilt modular clubhouse for courses 3 and 4.

 Courses 1 and 2 are located at La Moraleja residential estate (Alcobendas, Madrid).

 Courses 3 and 4 are located in the municipality of Algete.

 It has 6,000 shareholder members.
</item 9>

<item 10>
Guadarrama National Park
Sierra de Guadarrama National Park (in Spanish: "Parque Nacional de la Sierra de Guadarrama") is a national park in Spain, covering nearly 34,000 hectares, the
fifth largest in Spain's national parks system.

 The Guadarrama mountain range ("Sistema Central") contains some ecologically valuable areas, located in the Community of Madrid and Castile and León (provinces
of Segovia and Ávila).

 The law that regulates the recently approved national park was published in the BOE in  26, 2013 (2013--) .
</item 10>

<item 11>
Roque Cinchado
The Roque Cinchado is a rock formation, regarded as emblematic of the island of Tenerife (Canary Islands, Spain).

 It lies within the Teide National Park (a World Heritage Site) in the municipality of La Orotava, near the volcano of the same name, in the heart of the
island.

 The Roque Cinchado is one of the largest in the world by altitude, for the entire park totals more than 2000 metres.
</item 11>

<item 12>
Cay (volcano)
Cay is a stratovolcano in the South Volcanic Zone of the Andes in Aysén del General Carlos Ibáñez del Campo Region, Chile.

 The volcano is located 15 km northeast of the larger Maca Volcano and about 230 km of the Chile Trench at the intersection of NW-SE and NE-SW faults of the
Liquiñe-Ofqui Fault Zone.

 The volcano is composed from basalt and dacite and there is no evidence of Holocene activity.

 Below 1000m, several parasitic cones lie on the southwest flank of the volcano.
</item 12>

<item 13>
Hermigua
Hermigua is a town and a municipality in the northeastern part of La Gomera in the province of Santa Cruz de Tenerife of the Canary Islands, Spain.

 It is located 12 km northwest of the island's capital, San Sebastián de la Gomera.

 The Garajonay National Park covers the southern part of the municipality.
</item 13>

<item 14>
Tenerife
Tenerife ( ; ] ) is the largest and most populated island of the seven Canary Islands.

 It is also the most populated island of Spain, with a land area of 2034.38 km2 and 898,680 inhabitants, 43 percent of the total population of the Canary
Islands.

 Tenerife is the largest and most populous island of Macaronesia.
</item 14>

<item 15>
Crater Lake National Park
Crater Lake National Park is a United States National Park located in southern Oregon.

 Established in 1902, Crater Lake National Park is the fifth-oldest national park in the U.S. and the only national park in Oregon.

 The park encompasses the caldera of Crater Lake, a remnant of a destroyed volcano, Mount Mazama, and the surrounding hills and forests.
</item 15>

<item 16>
Landes de Gascogne Regional Natural Park
Landes de Gascogne Regional Natural Park (French: "Parc naturel régional des Landes de Gascogne") is a protected area of pine forest, wetland and oceanic
coastline located in the Aquitaine region of southwestern France.
</item 16>

<item 17>
North Cascades National Park
North Cascades National Park is a U.S. National Park located in the state of Washington.

 The park is the largest of the three National Park Service units that comprise the North Cascades National Park Service Complex.

 Several national wilderness areas and British Columbia parkland adjoin the National Park.

 The park features rugged mountain peaks and protects portions of the North Cascades range.
</item 17>

<item 18>
Moel y Gydros
Moel y Gydros (English: Bare Hill of Gydros ) is a hill located just outside the Snowdonia National Park on the Gwynedd / Conwy border in North Wales.

 The B4501, Frongoch to Cerrigydrudion road skirts the hills lower slopes.
</item 18>

<item 19>
Gates of the Arctic National Park and Preserve
Gates of the Arctic National Park and Preserve is a U.S. National Park in Alaska.

 It is the northernmost national park in the U.S. (the entirety of the park lies north of the Arctic Circle) and the second largest at 8,472,506 acres ,
slightly larger in area than Belgium.

 The park consists primarily of portions of the Brooks Range of mountains.

 It was first protected as a U.S. National Monument on December 1, 1978, before becoming a national park and preserve two years later in 1980 upon passage of
the Alaska National Interest Lands Conservation Act.

 A large part of the park is protected in the Gates of the Arctic Wilderness which covers 7,167,192 acre .

 The wilderness area adjoins the Noatak Wilderness Area and together they form the largest contiguous wilderness in the United States.
</item 19>

<item 20>
Church of the Guanche People
The Church of the Guanche People (Spanish: "Iglesia del Pueblo Guanche" ) is a religious organisation, founded in 2001 in the city of San Cristóbal de La Laguna
(Tenerife, Canary Islands, Spain).

 It aims to perpetuate and spread the pagan religion of the ancient Guanche people.
</item 20>
=== END ITEM id=d224a3e6436e0b8c ===
