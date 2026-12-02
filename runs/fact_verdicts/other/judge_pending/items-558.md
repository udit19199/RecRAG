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

=== ITEM id=0c62b1f5418b14ce ===
Gold sentences and facts:
Sentence 0: The Country Music Hall of Fame and Museum in Nashville , Tennessee , is one of the world 's largest museums and research centers dedicated to the preservation and interpretation of American vernacular music . Chartered in 1964 , the museum has amassed one of the world 's most extensive musical collections .
  Fact 0.0: The Country Music Hall of Fame and Museum is in Nashville, Tennessee.
  Fact 0.1: The Country Music Hall of Fame and Museum is one of the world's largest museums dedicated to the preservation and interpretation of American vernacular music.
  Fact 0.2: The Country Music Hall of Fame and Museum is one of the world's largest research centers dedicated to the preservation and interpretation of American vernacular music.
  Fact 0.3: The Country Music Hall of Fame and Museum was chartered in 1964.
  Fact 0.4: The Country Music Hall of Fame and Museum has amassed one of the world's most extensive musical collections.
Sentence 1: Country Music Hall of Fame and Museum Established 1961 ( 1961 ) Location 222 5th Ave S Nashville , Tennessee 37203 Type Hall of fame Visitors 1.1 million in 2015 Director Kyle Young Website www.countrymusichalloffame.org
  Fact 1.0: The Country Music Hall of Fame and Museum was established in 1961.
  Fact 1.1: The Country Music Hall of Fame and Museum is located at 222 5th Ave S, Nashville, Tennessee 37203.
  Fact 1.2: The type of the Country Music Hall of Fame and Museum is Hall of fame.
  Fact 1.3: The Country Music Hall of Fame and Museum had 1.1 million visitors in 2015.
  Fact 1.4: The director of the Country Music Hall of Fame and Museum is Kyle Young.
  Fact 1.5: The website of the Country Music Hall of Fame and Museum is www.countrymusichalloffame.org.

Retrieved items:
<item 1>
Country Music Hall of Fame and Museum
Nearly 200,000 sound recordings , including an estimated 98 % of all pre-World War II country recordings released commercially Approximately 500,000 photographs
More than 30,000 moving images on film , video and digital formats , including Glen Campbell narrating the history of country music ; rare documentary footage
of a father and son buck - dancing at the 1932 Old - time Fiddlers ' Convention in Star , North Carolina ; and archival footage featuring Hall of Fame members
the Jordanaires , the Louvin Brothers , Patsy Montana , Webb Pierce , Marty Robbins , Jimmie Rodgers , and Carl Smith . Hundreds of historic musical instruments
, featuring Mother Maybelle Carter 's Gibson L - 5 , Earl Scruggs 's banjo , Bob Wills 's fiddle , and Bill Monroe 's mandolin .
</item 1>

<item 2>
Rock and Roll Hall of Fame
1 Artists with four or more songs 2.3 25th anniversary concert 3 Inductees 3.1 Performers 3.2 Early Influences 3.3 Ahmet Ertegun Award for Lifetime Achievement
3.4 Award for Musical Excellence 4 Library and archives 5 Criticism 5.1 2007 vote controversy 5.2 The Monkees controversy 6 See also 7 References 8 External
links Foundation and museum ( edit ) Founder Ahmet Ertegun assembled a team that included attorney Suzan Evans , Rolling Stone magazine editor and publisher
Jann S. Wenner , attorney Allen Grubman , and record executives Seymour Stein , Bob Krasnow , and Noreen Woods . The Foundation began inducting artists in 1986
, but the Hall of Fame still had no home . The search committee considered several cities , including Philadelphia ( home of Bill Haley and American Bandstand )
, Memphis ( home of Sun Studios and Stax Records ) , Detroit ( home of Motown Records ) , Cincinnati ( home of King Records ) , New York City , and Cleveland .
</item 2>

<item 3>
Country Music Hall of Fame and Museum
Current museum ( edit ) To become more accessible , in May 2001 the Country Music Hall of Fame and Museum moved to a new , 130,000 - square - foot ( 12,000 m )
facility in the heart of downtown Nashville 's arts and entertainment district . In 2014 , the museum unveiled a $100 million expansion , doubling its size to
350,000 square feet of galleries , archival storage , education classrooms , retail stores , and special event space . In the museum 's core exhibition , Sing
Me Back Home : A Journey Through Country Music , visitors are immersed in the history and sounds of country music , its origins and traditions , and the stories
and voices of many of its architects . The story is revealed through artifacts , photographs , and text panels , recorded sound , vintage video , and
interactive touchscreens . Sing Me Back Home is enhanced by numerous , rotating limited - engagement exhibits . The new ACM Gallery and the Dinah and Fred
Gretsch Family Gallery offer visitors a hands - on immersion into today 's country music with artifacts from today 's country stars and a series of technology -
enhanced activities .
</item 3>

<item 4>
Country Music Hall of Fame and Museum
1582778 ° N 86.7761611 ° W ﻿ / 36.1582778 ; - 86.7761611 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Country_Music_Hall_of_Fame_and_Museum&oldid=817101743 '' Categories : American country music American music awards
Music halls of fame Halls of fame in Tennessee Music museums in Tennessee Museums in Nashville , Tennessee Institutions accredited by the American Alliance of
Museums Organizations established in 1964 Museums established in 1967 1961 establishments in Tennessee Country Music Hall of Fame inductees Hidden categories :
Use mdy dates from October 2017 Articles needing additional references from May 2016 All articles needing additional references Coordinates on Wikidata Talk
Contents About Wikipedia Deutsch Español فارسی Français 한국어 Bahasa Indonesia Italiano Nederlands 日本 語 Norsk Русский Simple English Svenska 中文 Edit links This
page was last edited on 26 December 2017 , at 04 : 35 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may
apply .
</item 4>

<item 5>
Country Music Hall of Fame and Museum
Located at the head of Music Row , the museum was erected on the site of a small Nashville city park . At this point , artifacts began to be displayed and a
small library was begun in a loft above one of the museum 's galleries . Early in the 1970s the basement of the museum building was partially complete , and
library expansion began , embracing not only recordings but also books and periodicals , sheet music and songbooks , photographs , business documents , and
other materials . At the outset , CMA staff had run the museum , but by 1972 the museum ( already governed by its own independent board of directors ) acquired
its own small staff , which has steadily increased to over 150 full - time professionals . Building expansion took place in 1974 , 1977 , and 1984 to store and
display the museum 's growing collection of costumes , films , historic cars , musical instruments , and other artifacts . An education department was created
to conduct ongoing programs with Middle Tennessee schools , an oral history program was begun , and a publications department was launched to handle books , as
well as the Journal of Country Music .
</item 5>

<item 6>
Country Music Hall of Fame and Museum
Nashville , Tenn. : Country Music Foundation , 1990 . N.B. : The structure as described in this document is the original one which had opened in 1967 ; the book
( amply ill . in b&w and col . ) describes the work , collections , etc. of the center 's Hall of Fame , Museum ( which includes a library ) , and recording
studio , and also gives an account of the development and various aspects of the country music industry . ISBN 0 - 915608 - 12 - X References ( edit ) ^ Jump up
to : `` About '' . Country Music Hall of Fame . Retrieved January 14 , 2016 . Jump up ^ McCall , Michael ( 2012 ) . The Encyclopedia of Country Music Second
Edition . Oxford University Press . pp. 105 -- 106 . ISBN 0195395638 . Jump up ^ `` Home '' . Studio B. Retrieved August 26 , 2017 . Jump up ^ `` Country Music
Hall of Fame promotes four to VP roles '' . Nashville Post .
</item 6>

<item 7>
Country Music Hall of Fame and Museum
Award recipients are determined through a two - stage balloting process ; the first round of voting narrows each category to five candidates ; the second round
selects winners . The large select committee of electors that votes on Hall of Fame membership is composed of CMA members who have participated in the country
music industry for at least ten years . New Hall of Fame members receive special recognition in ceremonies at the Country Music Hall of Fame and Museum . Bas -
relief portraits cast in bronze honoring each Hall of Fame member were originally displayed at the Tennessee State Museum in downtown Nashville until the
Country Music Hall of Fame and Museum opened its own building in April 1967 ; in this barn - roofed facility at the head of Music Row , the bronze plaques
comprised a special exhibit . Today the plaques are displayed in a seventy - foot - high rotunda at the museum 's enlarged downtown Nashville facility . The
museum collection ( edit ) The museum 's archival and library storage , allows for the cultivation of the museum 's collection and includes more than 2.5
million artifacts .
</item 7>

<item 8>
Country Music Hall of Fame and Museum
In addition to the galleries , the museum has the 776 - seat CMA Theater , the Taylor Swift Education Center , and multi-purpose event rental spaces . Other
historic properties of the Country Music Hall of Fame and Museum include the letterpress operation Hatch Show Print ( located inside the museum ) and Historic
RCA Studio B ( located on Music Row ) , Nashville 's oldest surviving recording studio , where recordings by Elvis Presley , Dolly Parton , Waylon Jennings ,
and many others were made . The Country Music Hall of Fame and Museum has developed multiple platforms to make its collection accessible to a wider audience .
From weekly instrument demonstrations to its flagship songwriting program for schools , Words & Music , the museum offers an aggressive schedule of educational
programs . The museum also operates CMF Records , a Grammy - winning re-issue label ( The Complete Hank Williams and Night Train to Nashville : Music City
Rhythm & Blues , 1945 - 1970 ) ; and CMF Press , a book publishing arm that releases exhibit - related books in cooperation with Vanderbilt University Press and
other major trade publishing houses .
</item 8>

<item 9>
Country Music Hall of Fame and Museum
Thousands of items of clothing worn by country artists , including Hank Snow 's `` Golden Rocket '' Nudie suit , Jim Reeves 's tuxedo jacket , Gram Parsons 's
Nudie suit , Patsy Cline 's cocktail dress , Hank Williams 's Nudie suit , Johnny Cash 's black suit from The Johnny Cash Show , and the dress Carrie Underwood
wore when she won American Idol . Oral histories , scrapbooks , correspondence , fan club newsletters , sheet music , periodicals and books . Iconic Vehicles :
Elvis Presley 's 1960 `` Solid Gold '' Cadillac limousine , Webb Pierce 's 1962 Pontiac Bonneville convertible , and Jerry Reed 's 1980 Pontiac Trans Am from
Smokey and the Bandit II . Architecture and design ( edit ) When viewed from the air , the building forms a massive bass clef . The point on the sweeping arch
of the building suggests the tailfin of a 1959 Cadillac sedan . The building 's front windows resemble piano keys .
</item 9>

<item 10>
Rock and Roll Hall of Fame
There are exhibits about soul music , the Fifties , Sun Records , Atlantic Records , hip hop music , Cleveland 's rock and roll legacy , the music of the
Midwest , rock and roll radio and dee - jays , and the many protests against rock and roll . This gallery also has exhibits that focus on individual artists ,
including the Beatles , the Rolling Stones , Jimi Hendrix and others . Finally , the Ahmet M. Ertegun Exhibition Hall includes two theaters , one of which
features a film about the roots of rock and roll and one that features films on various subjects . The first floor of the museum is the entrance level . It
includes a cafe , a stage that the museum uses for various special performances and events throughout the year , and a section called `` Backstage Stories . ''
The second floor includes several interactive kiosks that feature programs on one - hit wonders and the Songs That Shaped Rock and Roll . This level also
includes a gallery with artifact - filled exhibits about Les Paul , Alan Freed , Sam Phillips and the evolution of audio technology . Visitors enter the Hall of
Fame section of the museum on the third floor .
</item 10>

<item 11>
Country Music Hall of Fame and Museum
The building 's front windows resemble piano keys . The tower on top of the Rotunda that extends down the Hall of Fame is a replica of the distinctive diamond -
shaped WSM radio tower , which was originally built in 1932 just south of Nashville and is still in operation . The Rotunda itself is replete with symbolic
architectural elements . For example , the exterior of this cylindrical structure can be viewed variously as a drum kit , a rural water tower , or grain silo .
The four disc tiers of the Rotunda 's roof evoke the evolution of recording technology -- the 78 , the vinyl LP , the 45 , and the CD . Stone bars on the
Rotunda 's outside wall symbolize the notes of the Carter Family 's classic song `` Will the Circle Be Unbroken , '' while the title of the song rings the
interior of the structure . The Hall of Fame member 's plaques housed within the Rotunda are reminiscent of notes on a musical staff .
</item 11>

<item 12>
Country Music Hall of Fame and Museum
Country Music Hall of Fame and museum - wikipedia Country Music Hall of Fame and museum Jump to : navigation , search This article needs additional citations
for verification . Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( May 2016 ) (
Learn how and when to remove this template message ) Country Music Hall of Fame and Museum Established 1961 ( 1961 ) Location 222 5th Ave S Nashville ,
Tennessee 37203 Type Hall of fame Visitors 1.1 million in 2015 Director Kyle Young Website www.countrymusichalloffame.org The Country Music Hall of Fame and
Museum in Nashville , Tennessee , is one of the world 's largest museums and research centers dedicated to the preservation and interpretation of American
vernacular music . Chartered in 1964 , the museum has amassed one of the world 's most extensive musical collections .
</item 12>

<item 13>
Country Music Hall of Fame and Museum
Timeline ( edit ) 1961 : Country Music Association established the Country Music Hall of Fame 1964 : CMA chartered the not - for - profit Country Music
Foundation ( CMF ) , which operates the Country Music Hall of Fame and Museum 1967 : Country Music Hall of Fame and Museum opened on Music Row 1987 : Museum
earned accreditation from the American Alliance of Museums 2000 : December 31 , museum closed its doors on Music Row 2001 : May 17 , museum opened in downtown
Nashville 2013 : October 12 , Hatch Show Print opened to the public 2014 : New expansion opened , more than doubling the size of the building 2015 : For the
first time , the museum had more than one million visitors in a calendar year Senior leadership ( edit ) Kyle Young , CEO Sharon Brawner , Senior Vice President
of Marketing and Sales Carolyn Tate , Senior Vice President of Museum Services Nina Burghard , Senior Vice President of Financial Services and Operations Lisa
Purcell , Vice President of Development See also ( edit ) Country music portal List of Country Music Hall of Fame inductees Further reading ( edit ) The Country
Music Hall of Fame & Museum .
</item 13>

<item 14>
Country Music Hall of Fame and Museum
Similarly , modular exhibit stations and vinyl floors evoke a recording studio environment on the Second Floor . Architect : Tuck - Hinton Architects , PLC
Exhibit Designer : Ralph Appelbaum Associates Inc .
</item 14>

<item 15>
Country Music Hall of Fame and Museum
Nashville Post . February 17 , 2015 . Retrieved January 19 , 2016 . External links ( edit ) Wikimedia Commons has media related to Country Music Hall of Fame
and Museum . Official website ( hide ) Nashville landmarks Existing AT&T Building Belmont Mansion Bicentennial Capitol Mall State Park Bluebird Café Bridgestone
Arena Centennial Park Cheekwood Country Music Hall of Fame First Tennessee Park Fort Nashborough Fort Negley Frist Center for the Visual Arts Gaylord Opryland
Resort Grand Ole Opry Greer Stadium The Hermitage Life & Casualty Tower Memorial Gymnasium Music City Center Nashville City Cemetery Nashville International
Airport Nashville Zoo at Grassmere Nissan Stadium Parthenon Ryman Auditorium Schermerhorn Symphony Center John Seigenthaler Pedestrian Bridge Tennessee
Performing Arts Center Tennessee State Capitol Tennessee State Museum Tennessee Tower Union Station Vanderbilt Stadium Former Opryland USA Starwood Amphitheatre
Sulphur Dell Coordinates : 36 ° 09 ′ 29.80 '' N 86 ° 46 ′ 34.18 '' W ﻿ / ﻿ 36.1582778 ° N 86.7761611 ° W ﻿ / 36.
</item 15>

<item 16>
Country Music Hall of Fame and Museum
Contents ( hide ) 1 History of the museum 2 Current museum 3 The Country Music Hall of Fame 4 The Museum collection 5 Architecture and design 6 Timeline 7
Senior leadership 8 See also 9 Further reading 10 References 11 External links History of the museum ( edit ) The Country Music Hall of Fame and Museum is one
of the world 's largest and most active popular music research centers and the world 's largest repository of country music artifacts . Early in the 1960s , as
the Country Music Association 's campaign to publicize country music was accelerating , CMA leaders determined that a new organization was needed to operate a
country music museum and to carry out research and education activities beyond CMA 's scope as a trade organization . Toward this end , the nonprofit Country
Music Foundation ( CMF ) was chartered by the state of Tennessee in 1964 to collect , preserve , and publicize information and artifacts relating to the history
of country music . Through CMF , industry leaders raised money to build the Country Music Hall of Fame and Museum , which opened on April 1 , 1967 .
</item 16>

<item 17>
Country Music Hall of Fame and Museum
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 17>

<item 18>
Rock and Roll Hall of Fame
Sam Phillips of Sun Studios fame and many others were stunned and disappointed that it ended up in Cleveland . `` The hall of fame should 've been in Memphis ,
certainly , '' wrote Peter Guralnick , author of an acclaimed two - volume Elvis Presley biography . Cleveland may also have been chosen as the organization 's
site because the city offered the best financial package . As The Plain Dealer music critic Michael Norman noted , `` It was $65 million ... Cleveland wanted it
here and put up the money . '' Co-founder Jann Wenner later said , `` One of the small sad things is we did n't do it in New York in the first place , '' but
then added , `` I am absolutely delighted that the Rock and Roll Hall of Fame and Museum is in Cleveland . '' During early discussions on where to build the
Hall of Fame and Museum , the Foundation 's board considered the Cuyahoga River . Ultimately , the chosen location was along East Ninth Street in downtown
Cleveland by Lake Erie , east of Cleveland Stadium .
</item 18>

<item 19>
Country Music Hall of Fame and Museum
Solid , earthy materials native to the Mid-South -- wood , concrete , steel , and stone -- were used in the building 's construction as a reminder of the music
's strong roots in the lives of working Americans . Georgia yellow pine adorns the floors of the Conservatory and is also found in the Hall of Fame Rotunda the
Ford Theater . Crab Orchard Stone from the East Tennessee mountains lend a homey , rustic touch to the Conservatory 's `` front porch '' atmosphere and is also
found on the Rotunda 's walls . The large steel beams supporting the Conservatory 's glass ceiling and walls conjure up images of rural railroad bridges . In
another transportation metaphor , the cascading water along the Grand Staircase calls to mind the mighty rivers that have inspired so much of our nation 's
music and have physically connected musicians in various regions of the nations . Musical symbolism continues within the museum galleries . Hardwood floors ,
curtain - like exhibit - case fronts , and low hanging lights suspended by cables create the backstage atmosphere of the Third Floor . Similarly , modular
exhibit stations and vinyl floors evoke a recording studio environment on the Second Floor .
</item 19>

<item 20>
Country Music Hall of Fame and Museum
The Country Music Hall of Fame ( edit ) Membership in the Country Music Hall of Fame , the highest honor a country music professional can receive , is extended
to performers , songwriters , broadcasters , musicians , and executives in recognition of their contributions to the development of country music . The Country
Music Hall of Fame honor was created in 1961 by the Country Music Association ( CMA ) ; the first inductees were Hank Williams , Jimmie Rodgers , and Fred Rose
. Roy Acuff , the first living artist to join the Hall of Fame , was elected in 1962 . The most recent inductees ( class of 2017 ) are Jerry Reed , Don Schlitz
and Alan Jackson . Over the Hall of Fame 's history , the number of new members inducted each year has varied from one to twelve ( no nominee was inducted in
1963 , no candidate having received sufficient votes ) . The election procedure is as follows : A small CMA nominating committee drafts slates of candidates
from each category ; categories have been defined variously over the years .
</item 20>
=== END ITEM id=0c62b1f5418b14ce ===

=== ITEM id=1539c8227628bc45 ===
Gold sentences and facts:
Sentence 0: Captain : Christopher Jones . About age 50 , of Harwich , a seaport in Essex , England , which was also the port of his ship Mayflower . He and his ship were veterans of the European cargo business , often carrying wine to England , but neither had ever crossed the Atlantic . By June 1620 , he and the Mayflower had been hired for the Pilgrims voyage by their business agents in London , Thomas Weston of the Merchant Adventurers and Robert Cushman . Historical marker in London honoring the Mayflower and Captain Jones .
  Fact 0.0: Christopher Jones was the captain of the Mayflower.
  Fact 0.1: Christopher Jones was about age 50.
  Fact 0.2: Christopher Jones was from Harwich, a seaport in Essex, England.
  Fact 0.3: Harwich was also the port of Christopher Jones's ship, the Mayflower.
  Fact 0.4: Christopher Jones and the Mayflower were veterans of the European cargo business.
  Fact 0.5: Christopher Jones and the Mayflower often carried wine to England.
  Fact 0.6: Neither Christopher Jones nor the Mayflower had ever crossed the Atlantic.
  Fact 0.7: By June 1620, Christopher Jones and the Mayflower had been hired for the Pilgrims' voyage by their business agents in London.
  Fact 0.8: Thomas Weston of the Merchant Adventurers was one of the business agents in London who hired the Mayflower for the Pilgrims' voyage.
  Fact 0.9: Robert Cushman was one of the business agents in London who hired the Mayflower for the Pilgrims' voyage.
  Fact 0.10: There is a historical marker in London honoring the Mayflower.
  Fact 0.11: There is a historical marker in London honoring Captain Jones.
Sentence 1: Captain Jones became master of the Mayflower 11 years prior to the Pilgrims ' voyage , sailing the ship cross-Channel taking English woolens to France and bringing French wine to London . In addition , he had also transported hats , hemp , Spanish salt , hops , and vinegar to Norway , and may have taken the Mayflower whaling in the North Atlantic in the Greenland area . She had traveled to Mediterranean ports , being then owned by Christopher Nichols , Robert Child , Thomas Short , and Christopher Jones , the ship 's master . In 1620 , Jones and Robert Child still owned their quarter shares in the ship , and it was from them that Thomas Weston chartered her in the summer of 1620 to undertake the Pilgrim voyage . Weston had a significant role in the Mayflower voyage , due to his membership in the Company of Merchant Adventurers , and he eventually traveled to the Plymouth Colony himself .
  Fact 1.0: Captain Jones became master of the Mayflower 11 years before the Pilgrims' voyage.
  Fact 1.1: Captain Jones sailed the Mayflower cross-Channel taking English woolens to France.
  Fact 1.2: Captain Jones sailed the Mayflower bringing French wine to London.
  Fact 1.3: Captain Jones also transported hats, hemp, Spanish salt, hops, and vinegar to Norway.
  Fact 1.4: Captain Jones may have taken the Mayflower whaling in the North Atlantic in the Greenland area.
  Fact 1.5: The Mayflower had traveled to Mediterranean ports.
  Fact 1.6: The Mayflower was owned by Christopher Nichols, Robert Child, Thomas Short, and Christopher Jones.
  Fact 1.7: Christopher Jones was the ship's master.
  Fact 1.8: In 1620, Christopher Jones still owned a quarter share in the Mayflower.
  Fact 1.9: In 1620, Robert Child still owned a quarter share in the Mayflower.
  Fact 1.10: Thomas Weston chartered the Mayflower from Jones and Child in the summer of 1620 to undertake the Pilgrim voyage.
  Fact 1.11: Weston had a significant role in the Mayflower voyage due to his membership in the Company of Merchant Adventurers.
  Fact 1.12: Thomas Weston eventually traveled to the Plymouth Colony himself.
Sentence 2: Aft on the main deck in the stern was the cabin for Master Christopher Jones , measuring about ten by seven feet ( 3 m × 2.1 m ) . Forward of that was the steerage room , which housed a whipstaff ( tiller extension ) for sailing control ; not a wheel , as in later ships . Also here was the ship 's compass and probably also berths for the ship 's officers . Forward of the steerage room was the capstan , a vertical axle used to pull in ropes or cables . Far forward on the main deck , just aft of the bow , was the forecastle space where the ship 's cook prepared meals for the crew ; it may also have been where the ship 's sailors slept .
  Fact 2.0: The cabin for Master Christopher Jones was aft on the main deck in the stern.
  Fact 2.1: The cabin for Master Christopher Jones measured about ten by seven feet (3 m × 2.1 m).
  Fact 2.2: The steerage room was forward of the cabin.
  Fact 2.3: The steerage room housed a whipstaff (tiller extension) for sailing control.
  Fact 2.4: The whipstaff was not a wheel, unlike in later ships.
  Fact 2.5: The ship's compass was also in the same area as the steerage room.
  Fact 2.6: The ship probably also had berths for the ship's officers in the steerage room area.
  Fact 2.7: The capstan was forward of the steerage room.
  Fact 2.8: The capstan was a vertical axle used to pull in ropes or cables.
  Fact 2.9: The forecastle space was far forward on the main deck, just aft of the bow.
  Fact 2.10: The ship's cook prepared meals for the crew in the forecastle space.
  Fact 2.11: The ship's sailors may also have slept in the forecastle space.

Retrieved items:
<item 1>
Mayflower
Mayflower - wikipedia Mayflower Jump to : navigation , search For other ships , see Mayflower ( ship ) . For other uses , see Mayflower ( disambiguation ) .
Mayflower in Plymouth Harbor by William Halsall ( 1882 ) Name : Mayflower Owner : Christopher Jones ( 1⁄4 of the ship ) Maiden voyage : Before 1609 Out of
service : 1622 -- 1624 Fate : most likely taken apart by Rotherhithe shipbreaker c. 1624 . General characteristics Class and type : Dutch cargo fluyt Tonnage :
180 tons + Length : c. 80 -- 90 ft ( 24 -- 27.5 m ) on deck , 100 -- 110 ft ( 30 -- 33.5 m ) overall . Decks : Around 4 Capacity : Unknown , but carried c. 135
people during the historical voyage to what they would call Plymouth Colony The Mayflower was an English ship that famously transported the first English
Puritans , known today as the Pilgrims , from Plymouth , England to the New World in 1620 .
</item 1>

<item 2>
Mayflower
At his death , his estate consisted of extensive footwear and other items of clothing , and made his daughter Priscilla and her husband John Alden quite
prosperous . No cattle or beasts of draft or burden were brought on the journey , but there were pigs , goats , and poultry . Some passengers brought family
pets such as cats and birds . Peter Browne took his large bitch mastiff , and John Goodman brought along his spaniel . Mayflower officers , crew , and others
According to author Charles Banks , the officers and crew of the Mayflower consisted of a captain , four mates , four quartermasters , surgeon , carpenter ,
cooper , cooks , boatswains , gunners , and about 36 men before the mast , making a total of about 50 . The entire crew stayed with the Mayflower in Plymouth
through the winter of 1620 -- 1621 , and about half of them died during that time . The remaining crewmen returned to England on the Mayflower , which sailed
for London on April 5 , 1621 . Crew members per various sources Banks states that the crew totaled 36 men before the mast and 14 officers , making a total of 50
.
</item 2>

<item 3>
Mayflower
Or some of the records of the period may have been lost . Voyage Speedwell and Mayflower Mayflower arrived in the `` Cape Cod fishhook '' , 11 November 1620 (
satellite photo , 1997 ) Approximately 65 passengers embarked the Mayflower in the middle of July 1620 at its home port in the Rotherhithe district of London on
the Thames river . The ship then proceeded down the Thames into the English Channel and then on to the south coast of England to anchor at Southampton Water .
The Mayflower waited there for a rendezvous on July 22 with the Speedwell . Speedwell was coming from Holland with English separatist Puritans , members of the
Leiden congregation who had been living in Holland to escape religious persecution in England . The two ships set sail for America around August 5 , but the
Speedwell sprang a leak shortly after , and the two ships were brought into Dartmouth for repairs . They made a new start after the repairs , and they were more
than 200 miles ( 320 km ) beyond Land 's End at the southwestern tip of England when Speedwell sprang another leak .
</item 3>

<item 4>
Mayflower
In addition , he had also transported hats , hemp , Spanish salt , hops , and vinegar to Norway , and may have taken the Mayflower whaling in the North Atlantic
in the Greenland area . She had traveled to Mediterranean ports , being then owned by Christopher Nichols , Robert Child , Thomas Short , and Christopher Jones
, the ship 's master . In 1620 , Jones and Robert Child still owned their quarter shares in the ship , and it was from them that Thomas Weston chartered her in
the summer of 1620 to undertake the Pilgrim voyage . Weston had a significant role in the Mayflower voyage , due to his membership in the Company of Merchant
Adventurers , and he eventually traveled to the Plymouth Colony himself . There were 26 vessels bearing the same name as the Pilgrim ship in the Port Books of
England in the reign of James I ( 1603 -- 1625 ) , and the reason for this popularity of the name has never been found . One particular Mayflower that has
caused historical confusion is a Mayflower erroneously identified as one of the 1620 Pilgrims .
</item 4>

<item 5>
Mayflower
It was now early September , and they had no choice but to abandon the Speedwell and make a determination on her passengers . This was a dire event , as the
ship had wasted vital funds and was considered very important to the future success of their settlement in America . Both ships returned to Plymouth , where
some of the Speedwell passengers joined the Mayflower and others returned to Holland . The Mayflower then continued on her voyage to America , and the Speedwell
was sold soon afterwards . Mayflower carried 102 passengers plus a crew of 25 to 30 officers and men , bringing the total to approximately 130 . According to
William Bradford , Speedwell was refitted and `` made many voyages ... to the great profit of her owners . '' Bradford later implied that the Speedwell 's
master used `` cunning and deceit '' to abort the voyage , possibly by causing leaks in the ship and motivated by a fear of starving to death in America .
Mayflower sets sail For more details on acquisition of the ship and the planning of the voyage , see Pilgrims ( Plymouth Colony ) . In early September , western
gales began to make the North Atlantic a dangerous place for sailing .
</item 5>

<item 6>
Mayflower
Other items included most of their clothing and bedding . The hold also stored the passengers ' personal weapons and military equipment -- armor , muskets ,
gunpowder , and shot , as well as swords and bandoliers . It also stored all the tools that the Pilgrims would need , as well as all the equipment and utensils
needed to prepare meals in the New World . It is also known that some Pilgrims loaded trade goods on board , including Isaac Allerton , William Mullins , and
possibly others ; these also most likely were stored in the cargo hold . Early history It is not known when and where the Mayflower was built , but it is likely
that she was launched at Harwich in the county of Essex , England . She was designated as `` of Harwich '' in the Port Books of 1609 -- 11 , although later
known as `` of London '' . Harwich was also the birthplace of Mayflower master Christopher Jones about 1570 . Captain Jones became master of the Mayflower 11
years prior to the Pilgrims ' voyage , sailing the ship cross-Channel taking English woolens to France and bringing French wine to London .
</item 6>

<item 7>
Mayflower
In 1624 , Thomas Russell supposedly added to part of a farmhouse already there with timbers from a ship , believed to be from the Pilgrim ship Mayflower ,
bought from a shipbreaker 's yard in Rotherhithe . The well - preserved structure was a tourist attraction , receiving visitors each year from all over the
world and particularly from America , but it is now privately owned and not open to the public . Second Mayflower Another ship called the Mayflower made a
voyage from London to Plymouth Colony in 1629 carrying 35 passengers , many from the Pilgrim congregation in Leiden that organized the first voyage . This was
not the same ship that made the original voyage with the first settlers . This voyage began in May and reached Plymouth in August . This ship also made the
crossing from England to America in 1630 ( as part of the Winthrop Fleet ) , 1633 , 1634 , and 1639 . It attempted the trip again in 1641 , departing London in
October of that year under master John Cole , with 140 passengers bound for Virginia . It never arrived . On October 18 , 1642 , a deposition was made in
England regarding the loss .
</item 7>

<item 8>
Mayflower
He was named in Mourt 's Relation , London 1622 , under a date of January 12 , 1621 as a leader of an expedition to rescue Pilgrims lost in the forest for
several days while searching for housing - roof thatch . It is unknown in what capacity he came to the Mayflower and his given name is unknown . The title of ``
Master '' indicates that he was a person of some authority and prominence in the company . He may have been a principal officer of the Mayflower . No more is
known of him ; he may have returned to England on the Mayflower 's April 1621 voyage or died of the illnesses that affected so many that first winter . Later
history Three of Mayflower 's owners applied to the Admiralty court for an appraisal of the ship on May 4 , 1624 , two years after Captain Jones ' death in 1622
; one of these applicants was Jones ' widow Mrs. Josian ( Joan ) Jones . This appraisal probably was made to determine the valuation of the ship for the purpose
of settling the estate of its late master .
</item 8>

<item 9>
Mayflower
Nathaniel Philbrick estimates between 20 and 30 sailors in her crew whose names are unknown . Nick Bunker states that Mayflower had a crew of at least 17 and
possibly as many as 30 . Caleb Johnson states that the ship carried a crew of about 30 men , but the exact number is unknown . Officers and crew Captain :
Christopher Jones . About age 50 , of Harwich , a seaport in Essex , England , which was also the port of his ship Mayflower . He and his ship were veterans of
the European cargo business , often carrying wine to England , but neither had ever crossed the Atlantic . By June 1620 , he and the Mayflower had been hired
for the Pilgrims voyage by their business agents in London , Thomas Weston of the Merchant Adventurers and Robert Cushman . Historical marker in London honoring
the Mayflower and Captain Jones . Masters Mate : John Clark ( Clarke ) , Pilot . By age 45 in 1620 , Clark already had greater adventures than most other
mariners of that dangerous era . His piloting career began in England about 1609 .
</item 9>

<item 10>
Mayflower
Time was measured with the ancient method of an hourglass . Arrival in America On November 9 , 1620 , they sighted present - day Cape Cod . They spent several
days trying to sail south to their planned destination of the Colony of Virginia , where they had obtained permission to settle from the Company of Merchant
Adventurers . However , strong winter seas forced them to return to the harbor at Cape Cod hook , well north of the intended area , where they anchored on
November 11 . The settlers wrote and signed the Mayflower Compact after the ship dropped anchor at Cape Cod , in what is now Provincetown Harbor , in order to
establish legal order and to quell increasing strife within the ranks . On Monday , November 27 , an exploring expedition was launched under the direction of
Capt . Christopher Jones to search for a suitable settlement site . As master of the Mayflower , Jones was not required to assist in the search , but he
apparently thought it in his best interest to assist the search expedition . There were 34 persons in the open shallop : 24 passengers and 10 sailors .
</item 10>
=== END ITEM id=1539c8227628bc45 ===

=== ITEM id=945b82b55c4f1517 ===
Gold sentences and facts:
Sentence 0: The gymnosperms are a group of seed - producing plants that includes conifers , cycads , Ginkgo , and gnetophytes . The term `` gymnosperm '' comes from the Greek composite word γυμνόσπερμος ( γυμνός gymnos , `` naked '' and σπέρμα sperma , `` seed '' ) , meaning `` naked seeds '' . The name is based on the unenclosed condition of their seeds ( called ovules in their unfertilized state ) . The non-encased condition of their seeds stands in contrast to the seeds and ovules of flowering plants ( angiosperms ) , which are enclosed within an ovary . Gymnosperm seeds develop either on the surface of scales or leaves , which are often modified to form cones , or solitary as in Yew , Torreya , Ginkgo .
  Fact 0.0: The gymnosperms are a group of seed-producing plants.
  Fact 0.1: Gymnosperms include conifers, cycads, Ginkgo, and gnetophytes.
  Fact 0.2: The term gymnosperm comes from the Greek composite word γυμνόσπερμος.
  Fact 0.3: The Greek word γυμνός (gymnos) means naked.
  Fact 0.4: The Greek word σπέρμα (sperma) means seed.
  Fact 0.5: The term gymnosperm means naked seeds.
  Fact 0.6: The name gymnosperm is based on the unenclosed condition of gymnosperm seeds.
  Fact 0.7: Gymnosperm ovules are called ovules in their unfertilized state.
  Fact 0.8: Gymnosperm seeds are not encased.
  Fact 0.9: The seeds and ovules of flowering plants (angiosperms) are enclosed within an ovary.
  Fact 0.10: Gymnosperm seeds develop either on the surface of scales or leaves.
  Fact 0.11: The scales or leaves on which gymnosperm seeds develop are often modified to form cones.
  Fact 0.12: Gymnosperm seeds can also be solitary, as in Yew, Torreya, and Ginkgo.

Retrieved items:
<item 1>
Gymnosperm
After syngamy ( joining of the sperm and egg cell ) , the zygote develops into an embryo ( young sporophyte ) . More than one embryo is usually initiated in
each gymnosperm seed . The mature seed comprises the embryo and the remains of the female gametophyte , which serves as a food supply , and the seed coat .
Genetics ( edit ) The first published sequenced genome for any gymnosperm was the genome of Picea abies in 2013 . References ( edit ) ^ Jump up to : ``
Gymnosperms on The Plant List '' . Theplantlist.org . Retrieved 2013 - 07 - 24 . ^ Jump up to : Raven , P.H. ( 2013 ) . Biology of Plants . New York : W.H.
Freeman and Co . Jump up ^ Jeffrey D. Palmer ; Douglas E. Soltis ; Mark W. Chase ( 2004 ) . `` The plant tree of life : an overview and some points of view '' .
American Journal of Botany. 91 ( 10 ) : 1437 -- 1445 .
</item 1>

<item 2>
Gymnosperm
Two spore types , microspores and megaspores , are typically produced in pollen cones or ovulate cones , respectively . Gametophytes , as with all heterosporous
plants , develop within the spore wall . Pollen grains ( microgametophytes ) mature from microspores , and ultimately produce sperm cells . Megagametophytes
develop from megaspores and are retained within the ovule . Gymnosperms produce multiple archegonia , which produce the female gamete . During pollination ,
pollen grains are physically transferred between plants from the pollen cone to the ovule . Pollen is usually moved by wind or insects . Whole grains enter each
ovule through a microscopic gap in the ovule coat ( integument ) called the micropyle . The pollen grains mature further inside the ovule and produce sperm
cells . Two main modes of fertilization are found in gymnosperms . Cycads and Ginkgo have motile sperm that swim directly to the egg inside the ovule , whereas
conifers and gnetophytes have sperm with no flagella that are moved along a pollen tube to the egg .
</item 2>

<item 3>
Gymnosperm
External links ( edit ) Wikimedia Commons has media related to Gymnosperm . Gymnosperm Database Gymnosperms on the Tree of Life Albert Seward ( 1911 ) . ``
Gymnosperms '' . Encyclopædia Britannica ( 11th ed . ) . Botany History of botany Subdisciplines Plant systematics Ethnobotany Paleobotany Plant anatomy Plant
ecology Phytogeography Geobotany Flora Phytochemistry Plant pathology Bryology Phycology Floristics Dendrology Plant groups Algae Archaeplastida Bryophyte
Non-vascular plants Vascular plants Spermatophytes Pteridophyte Gymnosperm Angiosperm Plant morphology ( glossary ) Plant cells Cell wall Phragmoplast Plastid
Plasmodesma Vacuole Tissues Meristem Vascular tissue Vascular bundle Ground tissue Mesophyll Cork Wood Storage organs Vegetative Root Rhizoid Bulb Rhizome Shoot
Stem Leaf Petiole Cataphyll Bud Sessility Reproductive ( Flower ) Flower development Inflorescence Umbel Raceme Bract Pedicellate Flower Whorl Floral symmetry
Floral diagram Floral formula Receptacle
</item 3>

<item 4>
Gymnosperm
Gymnosperm - wikipedia Gymnosperm Jump to : navigation , search Gymnosperms Temporal range : 370 -- 0 Ma PreЄ Є Pg Devonian - Present Various gymnosperms .
Scientific classification Kingdom : Plantae Subkingdom : Embryophyta ( unranked ) : Gymnospermae ( paraphyletic ) Divisions Pinophyta ( or Coniferophyta ) -
Conifers Ginkgophyta - Ginkgo Cycadophyta - Cycads Gnetophyta - Gnetum , Ephedra , Welwitschia Encephalartos sclavoi cone , about 30 cm long The gymnosperms are
a group of seed - producing plants that includes conifers , cycads , Ginkgo , and gnetophytes . The term `` gymnosperm '' comes from the Greek composite word
γυμνόσπερμος ( γυμνός gymnos , `` naked '' and σπέρμα sperma , `` seed '' ) , meaning `` naked seeds '' .
</item 4>

<item 5>
Gymnosperm
Agathis in Araucariaceae and Nageia in Podocarpaceae have broad , flat strap - shaped leaves . Cycads are the next most abundant group of gymnosperms , with two
or three families , 11 genera , and approximately 338 species . A majority of cycads are native to tropical climates and are most abundantly found in regions
near the equator . The other extant groups are the 95 - 100 species of Gnetales and one species of Ginkgo . Uses ( edit ) Gymnosperms have major economic uses .
Pine , fir , spruce , and cedar are all examples of conifers that are used for lumber , paper production , and resin . Some other common uses for gymnosperms
are soap , varnish , nail polish , food , gum , and perfumes . Life cycle ( edit ) Example of gymnosperm lifecycle Gymnosperms , like all vascular plants , have
a sporophyte - dominant life cycle , which means they spend most of their life cycle with diploid cells , while the gametophyte ( gamete - bearing phase ) is
relatively short - lived .
</item 5>

<item 6>
Gymnosperm
Diselma , Fitzroya , Callitris ( incl . Actinostrobus and Neocallitropsis ) , Thujopsis , Thuja , Fokienia , Chamaecyparis , Callitropsis , Cupressus ,
Juniperus , Xanthocyparis , Calocedrus , Tetraclinis , Platycladus , Microbiota Family Taxaceae : Austrotaxus , Pseudotaxus , Taxus , Cephalotaxus , Amentotaxus
, Torreya Diversity and origin ( edit ) There are more than 1000 extant or currently living species of gymnosperms in 88 plant genera belonging to 14 plant
families . It is widely accepted that the gymnosperms originated in the late Carboniferous period , replacing the lycopsid rainforests of the tropical region .
This appears to have been the result of a whole genome duplication event around 319 million years ago . Early characteristics of seed plants were evident in
fossil progymnosperms of the late Devonian period around 383 million years ago .
</item 6>

<item 7>
Gymnosperm
There is conflicting evidence on the question of whether the living gymnosperms form a clade . The fossil record of gymnosperms includes many distinctive taxa
that do not belong to the four modern groups , including seed - bearing trees that have a somewhat fern - like vegetative morphology ( the so - called `` seed
ferns '' or pteridosperms . ) When fossil gymnosperms such as Bennettitales , Caytonia and the glossopterids are considered , it is clear that angiosperms are
nested within a larger gymnosperm clade , although which group of gymnosperms is their closest relative remains unclear . For the most recent classification on
extant gymnosperms see Christenhusz et al. ( 2011 ) . There are 12 families , 83 known genera with a total of ca 1080 known species ( Christenhusz & Byng 2016 )
.
</item 7>

<item 8>
Gymnosperm
91 ( 10 ) : 1437 -- 1445 . doi : 10.3732 / ajb. 91.10. 1437 . PMID 21652302 . Jump up ^ Stevens , P.F. `` Angiosperm Phylogeny Website - Seed Plant Evolution ''
. Jump up ^ Hilton , Jason , and Richard M. Bateman. 2006 . Pteridosperms are the backbone of seed - plant phylogeny . Journal of the Torrey Botanical Society
133 : 119 - 168 ( abstract ) Jump up ^ Christenhusz , M.J.M. ; Reveal , J.L. ; Farjon , A. ; Gardner , M.F. ; Mill , R.R. ; Chase , M.W. ( 2011 ) . `` A new
classification and linear sequence of extant gymnosperms '' ( PDF ) . Phytotaxa. 19 : 55 -- 70 . Jump up ^ Christenhusz , M.J.M. ; Byng , J.W. ( 2016 ) .
</item 8>

<item 9>
Gymnosperm
The name is based on the unenclosed condition of their seeds ( called ovules in their unfertilized state ) . The non-encased condition of their seeds stands in
contrast to the seeds and ovules of flowering plants ( angiosperms ) , which are enclosed within an ovary . Gymnosperm seeds develop either on the surface of
scales or leaves , which are often modified to form cones , or solitary as in Yew , Torreya , Ginkgo . The gymnosperms and angiosperms together compose the
spermatophytes or seed plants . The gymnosperms are divided into six phyla . Organisms that belong to the Cycadophyta , Ginkgophyta , Gnetophyta , and Pinophyta
( also known as Coniferophyta ) phyla are still in existence while those in the Pteridospermales and Cordaitales phyla are now extinct .
</item 9>

<item 10>
Gymnosperm
By far the largest group of living gymnosperms are the conifers ( pines , cypresses , and relatives ) , followed by cycads , gnetophytes ( Gnetum , Ephedra and
Welwitschia ) , and Ginkgo biloba ( a single living species ) . Roots in some genera have fungal association with roots in the form of mycorrhiza ( Pinus ) ,
while in some others ( Cycas ) small specialised roots called coralloid roots are associated with nitrogen - fixing cyanobacteria . Contents ( hide ) 1
Classification 2 Diversity and origin 3 Uses 4 Life cycle 5 Genetics 6 References 7 External links Classification ( edit ) Further information : Spermatophyte
In early classification schemes , the gymnosperms ( Gymnospermae ) were regarded as a `` natural '' group . There is conflicting evidence on the question of
whether the living gymnosperms form a clade .
</item 10>
=== END ITEM id=945b82b55c4f1517 ===

=== ITEM id=5d296cd2fc2dd7f9 ===
Gold sentences and facts:
Sentence 0: Sir Nicholas Robert Hytner (born 7 May 1956) is an English theatre director, film director, and film producer.
  Fact 0.0: Sir Nicholas Robert Hytner was born on 7 May 1956.
  Fact 0.1: Sir Nicholas Robert Hytner is an English theatre director.
  Fact 0.2: Sir Nicholas Robert Hytner is an English film director.
  Fact 0.3: Sir Nicholas Robert Hytner is an English film producer.
Sentence 1: Maya Deren (April 29, 1917 – October 13, 1961), born Eleanora Derenkowskaia (Russian: Элеоно́ра Деренко́вская ), was a Russian-American filmmaker and one of the most important American experimental filmmakers and entrepreneurial promoters of the avant-garde in the 1940s and 1950s.
  Fact 1.0: Maya Deren was born on April 29, 1917.
  Fact 1.1: Maya Deren died on October 13, 1961.
  Fact 1.2: Maya Deren was born Eleanora Derenkowskaia.
  Fact 1.3: The birth name Eleanora Derenkowskaia is given in Russian as Элеоно́ра Деренко́вская.
  Fact 1.4: Maya Deren was a Russian-American filmmaker.
  Fact 1.5: Maya Deren was one of the most important American experimental filmmakers in the 1940s and 1950s.
  Fact 1.6: Maya Deren was one of the most important American entrepreneurial promoters of the avant-garde in the 1940s and 1950s.
Sentence 2:  Deren was also a choreographer, dancer, film theorist, poet, lecturer, writer and photographer.
  Fact 2.0: Maya Deren was also a choreographer.
  Fact 2.1: Maya Deren was also a dancer.
  Fact 2.2: Maya Deren was also a film theorist.
  Fact 2.3: Maya Deren was also a poet.
  Fact 2.4: Maya Deren was also a lecturer.
  Fact 2.5: Maya Deren was also a writer.
  Fact 2.6: Maya Deren was also a photographer.

Retrieved items:
<item 1>
Maya Deren Award
The American Film Institute Award for Independent Film and Video Artists, subtitled and generally known as the Maya Deren Award, was an award presented to
filmmakers and video artists by the American Film Institute to honor independent filmmaking.

 Named for the avant-garde experimental film artist Maya Deren, it was given from 1986 through 1996.
</item 1>

<item 2>
Takeshi Fukunaga
Takeshi Fukunaga is a Japanese filmmaker based in New York.

 His first feature film, "Out of My Hand" (2015) premiered in the Panorama section at the 65th Berlin International Film Festival and won the Top Prize at the
2015 Los Angeles Film Festival.

 The film was later released worldwide through Ava DuVernay’s distribution company, ARRAY.

 Takeshi was nominated for the John Cassavetes Award at the 2016 Independent Spirit Awards.

 In 2017, he was selected for The Residence by Cannes Film Festival's Cinéfondation to develop his second feature film.
</item 2>

<item 3>
Maya Deren
Maya Deren (April 29, 1917 – October 13, 1961), born Eleanora Derenkowskaia (Russian: Элеоно́ра Деренко́вская ), was a Russian-American filmmaker and one of the
most important American experimental filmmakers and entrepreneurial promoters of the avant-garde in the 1940s and 1950s.

 Deren was also a choreographer, dancer, film theorist, poet, lecturer, writer and photographer.
</item 3>

<item 4>
Nitish Roy
Nitish Roy is an Indian film art director, production designer, and costume designer in Hindi cinema and a Bengali Film Director, who is also known for his work
with art cinema directors, Shyam Benegal, Mrinal Sen and Govind Nihlani, Hindi mainstream cinema, directors like Rajkumar Santoshi, as well as international
directors like Mira Nair and Gurinder Chadha.
</item 4>

<item 5>
I Shot Andy Warhol
I Shot Andy Warhol is a 1996 American-British independent film about the life of Valerie Solanas and her relationship with the artist Andy Warhol.

 The film marked the debut of Canadian director Mary Harron.

 The film stars Lili Taylor as Valerie, Jared Harris as Andy Warhol, and Martha Plimpton as Valerie's friend Stevie.

 Stephen Dorff plays Warhol superstar Candy Darling.

 John Cale of The Velvet Underground wrote the film's score despite protests from former band member Lou Reed.

 Yo La Tengo plays an anonymous band that is somewhat reminiscent of the group.
</item 5>

<item 6>
Fayard Nicholas
Fayard Antonio Nicholas (October 20, 1914 – January 24, 2006) was an American choreographer, dancer and actor.

 He and his younger brother Harold Nicholas made up the Nicholas Brothers tap-dance duo, who starred in the MGM musicals "An All-Colored Vaudeville Show"
(1935), "Stormy Weather" (1943), "The Pirate" (1948), and "Hard Four" (2007).

 The Nicholas brothers also starred in the 20th Century-Fox musicals "Down Argentine Way" (1940), "Sun Valley Serenade" (1941), and "Orchestra Wives" (1942).
</item 6>

<item 7>
John Steiner
John Steiner (born 7 January 1941 in Chester, Cheshire) is an English actor.

 Tall, thin and gaunt, Steiner attended the Royal Academy of Dramatic Arts and worked for a few years at the BBC.

 Steiner featured in a lead role in a television production of "Design for Living" by Noël Coward.

 Later he found further work primarily in films including "Marat/Sade" (1967), and the original "Bedazzled" (1967) with Peter Cook and Dudley Moore.

 In 1969, Steiner was hired to play a part in the spaghetti western "Tepepa", and also appeared opposite Franco Nero in "White Fang", directed by Lucio Fulci.
</item 7>

<item 8>
At Land
At Land (1944) is a 15-minute silent experimental film written, directed by, and starring Maya Deren.

 It has a dream-like narrative in which a woman, played by Deren, is washed up on a beach and goes on a strange journey encountering other people and other
versions of herself.

 Deren once said that the film is about the struggle to maintain one's personal identity.
</item 8>

<item 9>
Illusions &amp; Mirrors
Illusions & Mirrors is a 2013 short film directed by Iranian-born American artist and filmmaker Shirin Neshat.

 The film, shot in black-and-white, stars Tarek Aylouch, Michael Markiewicz, and the Israeli-born American actress Natalie Portman.

 The film was commissioned by Dior, for which Portman is a spokesmodel, for the Miss Dior Expo at the Grand Palais, Paris.

 Shirin Neshat said that the film is a tribute to the black-and-white silent films made by such surrealist filmmakers as Man Ray, Jean Cocteau, Luis Buñuel, and
Maya Deren.
</item 9>

<item 10>
Terry Ray (actor)
He wrote and starred in two more shows at the Dorothy Chandler Pavilion, one co-starring Amanda Bynes and the other Hilary Duff.

<br><br>Terry is also the voice of the "Gaydar Gun", a spinoff toy from the film Gaydar.
</item 10>

<item 11>
Teiji Ito
Teiji Ito (伊藤貞司 , Itō Teiji , January 22, 1935 – August 16, 1982) was a Japanese composer and performer.

 He is best known for his scores for the avant-garde films by Maya Deren.

 The independent filmmaker, Barbara Hammer, continues to promote and educate the world about both Teiji and his wife, Maya Deren.
</item 11>

<item 12>
Mary Sweeney
Mary Sweeney is an American film producer, director, writer and film editor, who collaborated for 20 years with her husband, avant-garde American film director,
David Lynch.

 Sweeney worked with Lynch on several films and television series, most notably the original "Twin Peaks" series (1990), "Lost Highway" (1997), "The Straight
Story", (1999) and "Mulholland Drive" (2001).

 Sweeney is the Dino and Martha De Laurentiis Endowed Professor in the Writing Division of the School of Cinematic Arts at the University of Southern
California.

 She is the Chair of the Film Independent Board of Directors.
</item 12>

<item 13>
Nicholas Mele
Nicholas Mele is an actor who has starred in many movies and on television.

 His first movie role was in the 1976 movie "The Ritz".

 Other movie roles include "Some Kind of Hero" (1982) and "Young Doctors in Love" (1982).

 His most well-known film role was in the 1988 hit horror movie "" as Dennis Johnson.

 A year later, he reprised his role in the hit sequel "".

 His most recent movie is the 2003 film "The Great Gabble".
</item 13>

<item 14>
Mira Nair
Mira Nair (born 15 October 1957) is an Indian American filmmaker based in New York City.

 Her production company, Mirabai Films, specializes in films for international audiences on Indian society, whether in the economic, social or cultural spheres.

 Among her best known films are "Mississippi Masala", "The Namesake", the Golden Lion-winning "Monsoon Wedding" and "Salaam Bombay!

", which was nominated for the Academy Award for Best Foreign Language Film.
</item 14>

<item 15>
Nicholas Hytner
Sir Nicholas Robert Hytner (born 7 May 1956) is an English theatre director, film director, and film producer.

 He was previously the Artistic Director of London's National Theatre.

 His major successes while director include "Miss Saigon", "The History Boys" and "One Man, Two Guvnors".
</item 15>

<item 16>
Julia (1977 film)
Julia is a 1977 American drama film directed by Fred Zinnemann, from a screenplay by Alvin Sargent.

 It is based on a chapter from Lillian Hellman's book "Pentimento" about the author's relationship with a lifelong friend, "Julia," who fought against the Nazis
in the years prior to World War II.

 Hellman said the story was true, but critics have challenged its accuracy.

 The film in DeLuxe Color was produced by Richard Roth, with Julien Derode as executive producer and Tom Pevsner as associate producer.
</item 16>

<item 17>
John Steiner
He found himself in demand in Italy and moved there, appearing in a great number of Italian exploitation and B-films including police actioners ("Violent
Rome"), westerns ("Mannaja"), war films ("The Last Hunter"), nazisploitation ("Deported Women of the SS Special Section"), sci-fi adventure films ("Yor, the
Hunter from the Future"), and horror films, such as Mario Bava's "Shock", Dario Argento's "Tenebrae", and Ruggero Deodato's "Body Count".

 He also became a favourite of famed Italian filmmaker Tinto Brass, featuring in "Salon Kitty", the infamous "Caligula", "Action", and "Paprika".
</item 17>

<item 18>
In the Mirror of Maya Deren
The documentary In the Mirror of Maya Deren ("Im Spiegel der Maya Deren", 2002) is a film about avant garde filmmaker Maya Deren (1917-1961) by Austrian film
maker Martina Kudlacek.

 It is based on the biography "The Legend of Maya Deren".
</item 18>

<item 19>
Nina, the Flower Girl
Nina, the Flower Girl is a lost 1917 silent drama film produced by D. W. Griffith through his Fine Arts Films and distributed by Triangle Film Corporation.

 The film starred Bessie Love, an up-and-coming ingenue actress.

 It also marked the final acting role for Elmer Clifton, who was by then moving on to directing full-time.
</item 19>

<item 20>
Filmworks X: In the Mirror of Maya Deren
Filmworks X: In the Mirror of Maya Deren features a score for film by John Zorn.

 The album was released on Zorn's own label, Tzadik Records, in 2001 and contains music that Zorn wrote and recorded for the documentary film "In the Mirror of
Maya Deren" on the life and work of Maya Deren directed by Martina Kudlácek.
</item 20>
=== END ITEM id=5d296cd2fc2dd7f9 ===

=== ITEM id=58cc1a2a1eb32581 ===
Gold sentences and facts:
Sentence 0: Keisuke Kuwata (桑田 佳祐 , Kuwata Keisuke , born February 26, 1956) is a Japanese multi-instrumentalist, singer-songwriter, and frontman for the Southern All Stars, as well of his own solo band, the Kuwata band.
  Fact 0.0: Keisuke Kuwata's name is written 桑田 佳祐 (Kuwata Keisuke).
  Fact 0.1: Keisuke Kuwata was born February 26, 1956.
  Fact 0.2: Keisuke Kuwata is a Japanese multi-instrumentalist.
  Fact 0.3: Keisuke Kuwata is a Japanese singer-songwriter.
  Fact 0.4: Keisuke Kuwata is frontman for the Southern All Stars.
  Fact 0.5: Keisuke Kuwata has his own solo band, the Kuwata band.
Sentence 1: Moya Brennan, born Máire Ní Bhraonáin (] ), also known as Máire Brennan (born 4 August 1952), is an Irish folk singer, songwriter, harpist, and philanthropist.
  Fact 1.0: Moya Brennan was born Máire Ní Bhraonáin.
  Fact 1.1: Moya Brennan is also known as Máire Brennan.
  Fact 1.2: Moya Brennan was born 4 August 1952.
  Fact 1.3: Moya Brennan is an Irish folk singer.
  Fact 1.4: Moya Brennan is an Irish songwriter.
  Fact 1.5: Moya Brennan is an Irish harpist.
  Fact 1.6: Moya Brennan is an Irish philanthropist.

Retrieved items:
<item 1>
Kelly Metzger
Kelly Metzger is a Canadian voice and theater actress, born in Edmonton and based in Vancouver, British Columbia.

 After making her debut in the title role of "Anne of Green Gables", she performed on the stage with several Vancouver based theatrical companies.

 After this, she began a career in voice acting.

 Among her more noted voice acting roles are the English voice of Sayu Yagami in the anime series based on the "Death Note" manga, the character of Buttercup in
"Powerpuff Girls Z", the voice of Spitfire in "" (excluding the episode "Sonic Rainboom", where she was voiced by Nicole Oliver), the voice of Nya in the
Cartoon Network series "", and the voice of Sugar Sprinkles and Kora Dixon in "Littlest Pet Shop".

 She also voiced Makena in "".

 Metzger also does the singing voice of the character Gloriosa Daisy in the 2016 film "".
</item 1>

<item 2>
2015 Apia International Sydney – Women's Doubles
Tímea Babos and Lucie Šafářová were the defending champions, but chose not to participate together.

 Babos played alongside Kristina Mladenovic, but lost in the semifinals to Raquel Kops-Jones and Abigail Spears.

 Šafářová teamed up with Belinda Bencic, but lost in the first round to Kimiko Date-Krumm and Karolína Plíšková.

<br>
</item 2>

<item 3>
Heather Watson
Heather Miriam Watson (born 19 May 1992) is a British tennis player and a Wimbledon Mixed Doubles Champion.

 She is a former British No.1 and current British No. 2 behind Johanna Konta.
</item 3>

<item 4>
2014 Suzhou Ladies Open – Doubles
Tímea Babos and Michaëlla Krajicek were the defending champions, having won the event in 2013, however both players chose not to participate.
</item 4>

<item 5>
2014 Monterrey Open – Doubles
Tímea Babos and Kimiko Date-Krumm were the defending champions, but chose not to participate together.

 Babos played alongside Olga Govortsova, while Date-Krumm teamed up with Karolína Plíšková.

 The two teams were scheduled to meet in the semifinals, but Date-Krumm withdrew with a right leg injury.

<br>
</item 5>

<item 6>
Bruce Yonemoto
Bruce Yonemoto (born 1949) is a Japanese-American multimedia artist.

 His work has been recognized by the National Endowment for the Arts, the American Film Institute, The Rockefeller Foundation, the Maya Deren Award for
Experimental Film and Video, and a mid-career survey show at the Japanese American National Museum, in addition to major solo exhibitions at the
InterCommunication Center in Tokyo, the Institute of Contemporary Art the University of Pennsylvania, and the Kemper Museum in Kansas City, MO.

 Yonemoto was featured in the 2002 Corcoran Gallery Bienniel, in Washington D.C. Yonemoto was also a recipient of the Creative Capital Visual Arts Award in
2008.
</item 6>

<item 7>
Kate O'Beirne
Kate Walsh O'Beirne (September 23, 1949 – April 23, 2017) was the President of National Review Institute.

 She was the Washington editor of "National Review".

 Her column, "Bread and Circuses," covered Congress, politics, and U.S. domestic policy.
</item 7>

<item 8>
2010 Toray Pan Pacific Open – Doubles
Alisa Kleybanova and Francesca Schiavone were the defending champions.

 Both were present, but competed with different partners.Kleybanova competed with Hsieh Su-wei, but lost in the first round to Benešová and Záhlavová-Strýcová,
while Schiavone competed with Tathiana Garbin, however withdrew before their quarterfinal match against Lisa Raymond and Rennae Stubbs.
</item 8>

<item 9>
Kevin Mayer
Kevin Mayer (] , ] or ] , born 10 February 1992) is a French athlete specializing in combined events.

 A native of Drôme in southeast France, Mayer excelled in combined events from a young age; highlights from his youth career include winning gold medals in the
octathlon at the 2009 World Youth Championships and in the decathlon at the 2010 World Junior Championships and at the 2011 European Athletics Junior
Championships, establishing a new national junior record at the latter.
</item 9>

<item 10>
Two Horizons
Two Horizons is the fifth solo album by Irish singer Moya Brennan.

 It is her first full-length release under the name "Moya Brennan", as opposed to "Máire Brennan".

 The album was predominantly recorded in her home studio in Dublin and was nominated for a Grammy award.

 The album was recorded between 2002–2003 and first became available on 23 October 2003.

 It is also Brennan's first non-Christian album since her 1993 recording Misty Eyed Adventures.

 It is the most successful of her solo albums to date and the second to be Grammy-nominated.
</item 10>

<item 11>
Moya Brennan
Moya Brennan, born Máire Ní Bhraonáin (] ), also known as Máire Brennan (born 4 August 1952), is an Irish folk singer, songwriter, harpist, and philanthropist.

 She is the older sister of Enya and Brídín Brennan.

 She began performing professionally in 1970 when her family formed the band Clannad, and is considered as the "First Lady of Celtic Music".

 Moya released her first solo album in 1992 called "Máire", a successful venture.

 She has been nominated for two Grammys and has won an Emmy Award.

 She has recorded music for several soundtracks, including "Titanic", "To End All Wars" and "King Arthur".
</item 11>

<item 12>
Óró – A Live Session
Óró – A Live Session is a music album by Irish musician Máire Brennan, now known as "Moya Brennan".

 Just before the start of the German tour, Moya and her band recorded a "live session" album to have available for fans on the tour.

 She's tried to recreate some of the live feel with the band in the studio covering many of the songs she plays (and was about to play) in concert.

 The album will become more widely available subsequently, but originally was released in 2005.
</item 12>

<item 13>
My Match Is a Makin'
My Match Is A Makin' (English translation of opening track title) is a music album by Irish musicians Moya Brennan and Cormac de Barra.

 This is Moya's eighth studio album to be released.

 It was released on 14 April 2010 exclusively to concert goers on her Spring 2010 tour of the Netherlands.

 The album was re-released to a wider audience under the title Voices & Harps.
</item 13>

<item 14>
Keiko Utoku
Keiko Utoku (宇徳敬子 , "Utoku Keiko" , born April 7, 1967 in Izumi, Kagoshima, Japan) is a Japanese singer and songwriter under UK Sweet label.Keiko made first
debut with chorus part in band B.B.Queens then joined with J-pop female band Mi-Ke from 1991 to 1993, before starting a solo career.

 As a child, Utoku listened to a lot of music, including music made by Momoe Yamaguchi.

 She has written and sung many songs, such as "Wasurenagusa", and Sonic the Hedgehog fans remember her for her vocal work in the original version of the Sonic
CD video game's opening and closing themes in Japan and Europe, "Sonic – You Can Do Anything" and "Cosmic Eternity – Believe In Yourself" in 1993.

 In addition, she also provided Sonic's vocals in the game.

 At recent dates, she has released 15 singles, 5 digital singles, 4 studio albums, 1 mini and 2 best albums.
</item 14>

<item 15>
Kaze Hikaru
Kaze Hikaru (Japanese: 風光る , lit.

 "Shining Wind") is a Japanese manga series written and illustrated by Taeko Watanabe.

 Set in the "bakumatsu" period, the series follows Tominaga Sei, a young girl who poses as a boy named Kamiya Seizaburo so she can join the Mibu-Roshi (Special
Police; later known as the Shinsengumi).

 She befriends her sensei, Okita Sōji, who discovers her secret.
</item 15>

<item 16>
Keisuke Kuwata
Keisuke Kuwata (桑田 佳祐 , Kuwata Keisuke , born February 26, 1956) is a Japanese multi-instrumentalist, singer-songwriter, and frontman for the Southern All
Stars, as well of his own solo band, the Kuwata band.

 He has also done significant amount of scoring music for films.

 He went to Aoyama Gakuin University.
</item 16>

<item 17>
Marion O'Brien
Marion O'Brien is an Australian Paralympic table tennis player and athlete.

 At the 1964 Tokyo Games, she won a gold medal in the women's doubles C event with Daphne Ceeney, a silver medal in the women's javelin C event, and a bronze
medal in the women's singles C event.

 At the 1968 Tel Aviv Games, she won a silver medal in the women's doubles C event with Elaine Schreiber, and a bronze medal in the women's slalom C event.
</item 17>

<item 18>
Kate Berlant
Kate Berlant (born July 16, 1987) is an American stand-up comedian, actress, and writer.

 She is known for appearing on "The Meltdown with Jonah and Kumail" and starring in an episode of the Netflix original series "".

 With John Early, Berlant created the Vimeo original series "555" produced by Abso Lutely Productions.

 Her father is the artist Tony Berlant.
</item 18>

<item 19>
Karen Joy Fowler
Karen Joy Fowler (born February 7, 1950) is an American author of science fiction, fantasy, and literary fiction.

 Her work often centers on the nineteenth century, the lives of women, and alienation.
</item 19>

<item 20>
Koi Kaze
Koi Kaze (Japanese: 恋風 , lit.

 "Love Wind") is a Japanese manga series written and illustrated by Motoi Yoshida.

 It premiered in the September 2001 issue of "Evening" and ran for 29 chapters until its conclusion in the October 2004 issue.

 The individual chapters were collected and published in five "tankōbon" volumes by Kodansha.

 The series tells of the love affair that develops between 27-year-old Koshiro, and his 15-year-old sister, Nanoka.
</item 20>
=== END ITEM id=58cc1a2a1eb32581 ===
