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

This file has 1 items.

=== ITEM id=ea695d1ce94265d5 ===
Gold sentences and facts:
Sentence 0: "Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
  Fact 0.0: "Dunn Dunn" was produced by Born Immaculate and DJ Pooh.
  Fact 0.1: "Dunn Dunn" is the second single from Shawty Lo's debut solo album, "Units in the City".
  Fact 0.2: Part of Shawty Lo's third single, "Foolish," is played at the end of "Dunn Dunn".
  Fact 0.3: At the end of the "Dunn Dunn" video, "to be continued" is seen on the screen.
Sentence 1: In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro. On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public buildings and possible Confederate assets destroyed.
  Fact 1.0: In 1864, as feared by Jeremy F. Gilmer, Atlanta became the target of a major Union invasion.
  Fact 1.1: The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles.
  Fact 1.2: The battles included the Battle of Peachtree Creek, the Battle of Atlanta, the Battle of Ezra Church, and the Battle of Jonesboro.
  Fact 1.3: On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta.
  Fact 1.4: Hood evacuated Atlanta after a five-week siege mounted by Union Gen. William Sherman.
  Fact 1.5: On September 1, 1864, Hood ordered all public buildings and possible Confederate assets destroyed.
Sentence 2: The story opens with a brief first - person account of the funeral of Emily Grierson, an elderly Southern woman whose funeral is the obligation of their small town. It then proceeds in a non-linear fashion to the narrator's recollections of Emily's archaic and increasingly strange behavior throughout the years. Emily is a member of a family of the antebellum Southern aristocracy. After the Civil War, the family falls into hard times. She and her father, the last two of the clan, continue to live as if in the past; Emily's father refuses for her to marry. Her father dies when Emily is about the age of 30, which takes her by surprise. She refuses to give up his corpse, and the townspeople write it off as her grieving process. The townspeople pity Emily not only after her father's death, but also during his life when he would n't let Emily marry.
  Fact 2.0: The story opens with a brief first-person account of the funeral of Emily Grierson.
  Fact 2.1: Emily Grierson was an elderly Southern woman.
  Fact 2.2: Emily's funeral is the obligation of their small town.
  Fact 2.3: The story then proceeds in a non-linear fashion to the narrator's recollections of Emily's archaic and increasingly strange behavior throughout the years.
  Fact 2.4: Emily is a member of a family of the antebellum Southern aristocracy.
  Fact 2.5: After the Civil War, the family fell into hard times.
  Fact 2.6: Emily and her father were the last two of the clan.
  Fact 2.7: Emily and her father continued to live as if in the past.
  Fact 2.8: Emily's father refused for her to marry.
  Fact 2.9: Emily's father died when Emily was about the age of 30.
  Fact 2.10: His death took Emily by surprise.
  Fact 2.11: Emily refused to give up his corpse.
  Fact 2.12: The townspeople wrote off her refusal as her grieving process.
  Fact 2.13: The townspeople pity Emily after her father's death.
  Fact 2.14: The townspeople also pitied Emily during his life, when he would not let Emily marry.
Sentence 3: The discography of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia. Shawty Lo embarked on his career with the Southern hip hop group D4L. The discography consists of one studio album, one posthumous album, 15 mixtapes and 20 singles (including 12 as a featured artist).
  Fact 3.0: The discography is of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia.
  Fact 3.1: Shawty Lo embarked on his career with the Southern hip hop group D4L.
  Fact 3.2: The discography consists of one studio album.
  Fact 3.3: The discography consists of one posthumous album.
  Fact 3.4: The discography consists of 15 mixtapes.
  Fact 3.5: The discography consists of 20 singles, including 12 as a featured artist.

Retrieved items:
<item 1>
What Remains of Edith Finch
The Finches are an American family living on the coast of Washington state. Dubbed ``America's most unfortunate family, ''the Finches believe they are being
pursued by a curse; every member of the family, going back at least five generations, has died an untimely death, and only one child from each generation has
survived to have children of their own.
</item 1>

<item 2>
Scarlett O'Hara
deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline
Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal
uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen
(brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman
Catholicism Nationality Confederate, American
</item 2>

<item 3>
Darlington County, South Carolina
Darlington County is a county in the U.S. state of South Carolina. As of 2016, its estimated population was 67,234. Its county seat is Darlington. Hartsville is
the largest city in the county. Darlington County is home to the Darlington Raceway, which hosts the annual NASCAR Southern 500. Darlington County is also home
to Coker College in Hartsville. Darlington County was named by an act in March 1785.
</item 3>

<item 4>
Gone with the Wind (film)
Gone with the Wind is a 1939 American epic historical romance film, adapted from Margaret Mitchell's 1936 novel of the same name. The film was produced by David
O. Selznick of Selznick International Pictures and directed by Victor Fleming. Set in the American South against the backdrop of the American Civil War and the
Reconstruction era, the film tells the story of Scarlett O'Hara, the strong - willed daughter of a Georgia plantation owner. It follows her romantic pursuit of
Ashley Wilkes, who is married to his cousin, Melanie Hamilton, and her subsequent marriage to Rhett Butler. The leading roles are played by Vivien Leigh
(Scarlett), Clark Gable (Rhett), Leslie Howard (Ashley), and Olivia de Havilland (Melanie).
</item 4>

<item 5>
Thomas Plunkett
Thomas Plunkett (1841 - March 10, 1885) was a color bearer during the American Civil War. He carried the banner of the 21st Regiment Massachusetts Volunteer
Infantry at the Battle of Fredericksburg when a cannon blast took away both of his arms and wounded him in the chest. He pressed the flag against his chest with
what remained of his arms and continued until one of the color guard took the flag from him so he could retire. Both of his arms were eventually amputated, and
it would take another two years for him to recover. For his actions during the battle Plunkett received the Medal of Honor. Battery Plunkett, a battery of two
4-inch rapid firing guns at Fort Warren on Georges Island in Boston Harbor (MA), was completed in 1899 and named in his honor.
</item 5>

<item 6>
The Needle and the Damage Done
``The Needle and the Damage Done ''is a song by Neil Young that describes the destruction caused by the heroin addiction of musicians he knew. Though not
specifically about him, the song was inspired by the heroin addiction of his friend and Crazy Horse bandmate Danny Whitten. It previews the theme of the
Tonight's the Night album that reflects Young's grief over the heroin overdose and death of both Whitten and Bruce Berry, a roadie for Young and Crazy Horse.
</item 6>

<item 7>
James B. Simmons House
The James B. Simmons House, also known as the Simmons-Bond House, was built in 1903 by the noted Georgia architect E. Levi Prater for James B. Simmons, a
successful lumberman. The main occupants of the house have been the James B. Simmons and the Julius Belton Bond families. The property was add to the United
States National Register of Historic Places in 1983.
</item 7>

<item 8>
Margo Burns
Margo Burns is a historian (A.B., Mount Holyoke College, 1980, M.A., University of New Hampshire, 1991) specializing in the Salem witch trials and related
events, especially those in North Andover. She is an Associate Editor and Project Manager of the book "Records of the Salem Witch-Hunt" (Bernard Rosenthal,
Editor, Cambridge University Press, 2009). She resides in New Hampshire.
</item 8>

<item 9>
Found Drowned
Found Drowned is an oil painting by George Frederic Watts, c. 1850, inspired by Thomas Hood's 1844 poem "The Bridge of Sighs".
</item 9>

<item 10>
Audrey Rose (novel)
Audrey Rose is a novel written by Frank De Felitta, published in 1975. about a couple confronted with the idea that their young daughter might be the
reincarnation of another man's child. The book was inspired by an incident in which De Felitta's young son began displaying unusual talents and interests,
leading an occultist to suggest to De Felitta that the child might be remembering a previous life. The book was followed by a 1982 sequel, "For Love of Audrey
Rose".
</item 10>

<item 11>
Dunn Dunn
"Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third
single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
</item 11>

<item 12>
Louis F. Burns
Louis Francis Burns (January 2, 1920 – May 20, 2012) (Osage) was an American historian, author, and teacher, a leading expert on the history, mythology and
culture of the Osage Nation. Burns wrote more than a dozen books and scholarly works on the Osage people. In 2002 he was inducted into the Oklahoma Historians
Hall of Fame.
</item 12>

<item 13>
Cammie King
Eleanore Cammack ``Cammie ''King (August 5, 1934 -- September 1, 2010) was an American child actress. She is best known for her portrayal of`` Bonnie Blue
Butler'' in Gone with the Wind (1939). She also provided the voice for the doe ``Faline ''as a fawn in the animated Disney film, Bambi (1942).
</item 13>

<item 14>
Gone Girl (novel)
When Nick and Amy both lose their jobs in New York, they relocate to Nick's hometown in Missouri to help take care of Nick's sick mother. This causes their
marriage to take a turn -- Amy loved their life in New York and hates living in the midwest, and she soon begins to resent Nick for making her move to his
hometown.
</item 14>

<item 15>
Ashley Wilkes
Ashley is the man with whom Scarlett O'Hara is obsessed. Gentlemanly yet indecisive, he loves Scarlett, but finds he has more in common with Melanie, his
distant cousin and later his wife. However, he is tormented by his attraction to Scarlett. Unfortunately for him and Scarlett, his failure to deal with his true
feelings for her ruins any chance she has for real happiness with Rhett Butler. Ashley is a complicated character. He is not sympathetic to the cause of the
North. However, he is n't an ardent Confederate patriot, either. What Ashley loves about the South is the serene, peaceful life that he and his dear ones know
at Twelve Oaks and similar plantations. At one point (following the war) he comments to Scarlett that ``had the war not come he would have spent his life
happily buried at Twelve Oaks. ''
</item 15>

<item 16>
John Doby Kennedy
John Doby Kennedy (January 5, 1840 – April 14, 1896) was a general in the Confederate States Army during the American Civil War, as well as a post-war planter,
attorney, politician, and the 57th Lieutenant Governor of South Carolina serving under Governor Johnson Hagood.
</item 16>

<item 17>
Col. Crawford Burn Site Monument
The Colonel Crawford Burn Site Monument is a war monument in rural Wyandot County, Ohio, United States. Placed in the 1870s, it commemorates the death by
burning of Colonel William Crawford during the concluding years of the American Revolution. The stone monument itself was long the subject of local interest,
and it has been named a historic site.
</item 17>

<item 18>
I Sang Dixie
"I Sang Dixie" is a song written and recorded by American country music artist Dwight Yoakam. It was released in October 1988 as the second single from his
album "Buenas Noches from a Lonely Room". In 1989, "I Sang Dixie" went to number one on the US Country chart.
</item 18>

<item 19>
Mount Olive, Bradley County, Arkansas
Mount Olive is an unincorporated community in Bradley County, Arkansas, United States. It is the location of (or is the nearest community to) Mt. Olive
Rosenwald School, which is located on Bradley Rd. 45 and is listed on the National Register of Historic Places.
</item 19>

<item 20>
That Ain't No Way to Go
``That Ai n't No Way To Go ''Single by Brooks & Dunn from the album Hard Workin 'Man B - side`` I Ca n't Put Out This Fire'' Released March 28, 1994 Format CD
Single, 7 ''Recorded 1992 -- 1993 Genre Country Length 3: 37 Label Arista 12669 Songwriter (s) Kix Brooks Don Cook Ronnie Dunn Producer (s) Don Cook Scott
Hendricks Brooks & Dunn singles chronology ``Rock My World (Little Country Girl)'' (1993)`` That Ai n't No Way To Go ''(1994) ``She's Not the Cheatin' Kind''
(1994)`` Rock My World (Little Country Girl) ''(1993) ``That Ai n't No Way To Go'' (1994)`` She's Not the Cheatin 'Kind ''(1994)
</item 20>

<item 21>
Old Sparky
It was the sole means of execution in Florida from 1924 until 2000, when the Florida State Legislature, under pressure from the U.S. Supreme Court, signed
lethal injection into law. Although no one has been executed in this manner since 1999, prisoners awaiting execution on Florida's death row may still be
electrocuted at their request. It is currently located in Florida State Prison on the outskirts of Starke. It was notorious for frequent malfunctions in the
1990s, namely in the cases of Jesse Tafero (executed May 4, 1990), Pedro Medina (executed March 25, 1997) and Allen Lee Davis (executed July 8, 1999).
Reportedly, six - inch flames shot out of Tafero's head and 12 - inch flames shot out of Medina's head, raising the question whether use of the electric chair
was cruel and unusual punishment. After the Medina execution, Florida Attorney General Bob Butterworth commented, ``People who wish to commit murder, they'd
better not do it in the state of Florida because we may have a problem with the electric chair. ''
</item 21>

<item 22>
Benjamin C. Wilder House
The Benjamin C. Wilder House is an historic house at 1267 Main Street (Maine State Route 164) in Washburn, Maine. Built about 1852, it is a well-preserved
example of mid-19th century vernacular architecture in northern Aroostook County, built in the first decade after widespread settlement began of the area. The
house was listed on the National Register of Historic Places in 1987. It is now owned by the local Salmon Brook Historical Society and operated as a historic
house museum.
</item 22>

<item 23>
The Bronx
Starting in the 1970s, the Bronx often symbolized violence, decay, and urban ruin. The wave of arson in the South Bronx in the 1960s and 1970s inspired the
observation that "The Bronx is burning": in 1974 it was the title of both a New York Times editorial and a BBC documentary film. The line entered the
pop-consciousness with Game Two of the 1977 World Series, when a fire broke out near Yankee Stadium as the team was playing the Los Angeles Dodgers. Numerous
fires had previously broken out in the Bronx prior to this fire. As the fire was captured on live television, announcer Howard Cosell is wrongly remembered to
have said something like, "There it is, ladies and gentlemen: the Bronx is burning". Historians of New York City frequently point to Cosell's remark as an
acknowledgement of both the city and the borough's decline. A new feature-length documentary film by Edwin Pagan called Bronx Burning is in production in 2006,
chronicling what led up to the numerous arson-for-insurance fraud fires of the 1970s in the borough.
</item 23>

<item 24>
Mary Chesnut's Civil War
Mary Chesnut's Civil War is an annotated collection of the diaries of Mary Boykin Chesnut, an upper-class planter who lived in South Carolina during the
American Civil War. The diaries were extensively annotated by historian C. Vann Woodward and published by Yale University Press in 1981. For his work on the
book, Woodward was awarded the 1982 Pulitzer Prize for History.
</item 24>

<item 25>
Thomas Mitchell (actor)
Thomas John Mitchell (July 11, 1892 -- December 17, 1962) was an American actor. Among his most famous roles in a long career are those of Gerald O'Hara in Gone
with the Wind, Doc Boone in Stagecoach, Uncle Billy in It's a Wonderful Life and Mayor Jonas Henderson in High Noon. Mitchell was the first male actor to win an
Oscar, an Emmy, and a Tony Award.
</item 25>

<item 26>
American Civil War
Eight remaining slave states continued to reject calls for secession. Outgoing Democratic President James Buchanan and the incoming Republicans rejected
secession as illegal. Lincoln's March 4, 1861, inaugural address declared that his administration would not initiate a civil war. Speaking directly to the
``Southern States '', he attempted to calm their fears of any threats to slavery, reaffirming,`` I have no purpose, directly or indirectly to interfere with the
institution of slavery in the United States where it exists. I believe I have no lawful right to do so, and I have no inclination to do so.'' After Confederate
forces seized numerous federal forts within territory claimed by the Confederacy, efforts at compromise failed and both sides prepared for war. The Confederates
assumed that European countries were so dependent on ``King Cotton ''that they would intervene, but none did, and none recognized the new Confederate States of
America.
</item 26>

<item 27>
List of American Horror Story: Roanoke characters
Cricket Marlowe (portrayed by Leslie Jordan in My Roanoke Nightmare) is a famous medium who assists Lee in finding her lost daughter, Flora. Hailing from New
Orleans, Cricket has assisted on several missing persons cases with the FBI who first discovered his gift when he was nine and found keys for his grandmother.
After intercepting that there was a lost child on Roanoke Island, Cricket arrives at Shelby, Lee, and Matt's home, offering his assistance in the search for
Flora. While Lee initially was n't convinced Cricket could be of any use, she is persuaded of his abilities when he correctly identifies the place in her her
and Lee found Flora when she was hiding, as well as identifying Priscilla, an entity in which Flora had been in contact with, of which nobody knew what it was.
He summons the Butcher to learn of Flora's whereabouts, and is informed that she is being hidden by Priscilla so the Butcher wo n't kill her.
</item 27>

<item 28>
The Devil Went Down to Georgia
The song is written in the key of D minor. Vassar Clements originally wrote the basic melody an octave lower, in a tune called ``Lonesome Fiddle Blues
''released on Clements' self - titled 1975 album on which Charlie Daniels played guitar. The Charlie Daniels Band moved it up an octave and put words to it. The
song's verses are closer to being spoken rather than sung (i.e., recitation), and tell the story of a boy named Johnny, in a variant on the classic deal with
the Devil. The performances of Satan and Johnny are played as instrumental bridges. The song was the band's biggest hit, reaching number three on the Billboard
Hot 100. It is featured in the 1980 film Urban Cowboy, whose choreographer, Patsy Swayze, claims that she set the song's tempo.`` How fast can you dance it?''
Daniels asked. ``How fast can you play it? ''Swayze replied, but considering that the song was recorded in December 1978 and Urban Cowboy was filmed in 1979, it
would have been impossible for Swayze to set the recorded song's tempo.
</item 28>

<item 29>
Dunn Center, North Dakota
Dunn Center is a city in Dunn County, North Dakota, United States. The population was 146 at the 2010 census. Dunn Center was founded in 1914.
</item 29>

<item 30>
True Grit (1969 film)
Frank Ross (John Pickard) is murdered by his hired hand, Tom Chaney (Jeff Corey). Ross's young daughter, Mattie (Kim Darby), travels to Fort Smith, Arkansas,
where she hires aging U.S. Marshal Reuben ``Rooster ''J. Cogburn (John Wayne) to bring Chaney in, raising his fee by shrewdly horse trading with Colonel
Stonehill (Strother Martin). Mattie has heard that Cogburn has`` true grit.'' She gives him a payment to track and capture Chaney, who has taken up with outlaw
``Lucky ''Ned Pepper (Robert Duvall) in Indian Territory (modern - day Oklahoma).
</item 30>

<item 31>
Alamo, Tennessee
Alamo is a town in Crockett County, Tennessee. Its population was 2,461 at the time of the 2010 U.S. Census. Alamo, for historical reasons, is the county seat
of Crockett County (see Davy Crockett and the Alamo). Alamo is located in the central part of West Tennessee, about 30 miles from the Mississippi River.
</item 31>

<item 32>
Battle of Bunker Hill
Battle of Bunker Hill Part of the American Revolutionary War Death of General Warren at the Battle of Bunker Hill by John Trumbull Date June 17, 1775 Location
Charlestown, Massachusetts 42 ° 22 ′ 34.9 ''N 71 ° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Coordinates: 42 ° 22 ′ 34.9 ''N 71
° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Result Pyrrhic British victory Territorial changes British capture Charlestown
Peninsula Belligerents United Colonies Connecticut Massachusetts New Hampshire Rhode Island Great Britain Commanders and leaders William Prescott Israel Putnam
Joseph Warren † John Stark William Howe Thomas Gage Sir Robert Pigot James Abercrombie † Henry Clinton Samuel Graves John Pitcairn † Strength ~ 2,400 3,000 +
Casualties and losses 115 killed,
</item 32>

<item 33>
Thomas Clarke Rye
Thomas Clarke Rye (June 2, 1863September 12, 1953) was an American politician who served as Governor of Tennessee from 1915 to 1919. An ardent supporter of
prohibition of alcoholic beverages, he helped reunify the state's Democratic Party, which had been divided over the
</item 33>

<item 34>
The Other House
The Other House is a novel by Henry James, first published as a serial in the "Illustrated London News" in 1896 and then as a book later the same year. Set in
England, this book is something of an oddity in the James canon for its plot revolving around a murder. The novel was originally planned as a play called "The
Promise". James sketched a scenario for the play in 1893, but it didn't interest theater managers. In 1896 James converted the scenario into "The Other House"
for publication in a popular weekly magazine. He converted the novel back into a play in 1909, but it again failed to be produced.
</item 34>

<item 35>
Cedar Creek (Dix River tributary)
Cedar Creek, located in Lincoln County in south-central Kentucky, USA, is an tributary to the Dix River. Via the Dix, Kentucky and Ohio rivers, it is part of
the Mississippi River watershed. In 2002, a section of Cedar Creek was impounded to form Cedar Creek Lake.
</item 35>

<item 36>
Stephen Dunn (sound engineer)
Stephen Dunn (December 26, 1894 – February 3, 1980) was an American sound engineer. He won two Academy Awards in the category Best Sound Recording and was
nominated twice more in the same category.
</item 36>

<item 37>
Ellen Hamlin
Ellen Vesta Emery Hamlin (September 14, 1835 – February 1, 1925) was the second wife of Vice President Hannibal Hamlin who served in the first term of the
administration of President Abraham Lincoln. They were married a year after the death of his first wife Sarah Jane Emery in 1855 who was also her half-sister.
She had two children with Hannibal Hamlin: Hannibal Emery, who later became the attorney general of Maine, and Frank. Hamlin also had four children from his
first marriage: George Hamlin, Charles Hamlin, Cyrus Hamlin, and Sarah Hamlin Batchelder.
</item 37>

<item 38>
Whiskey River
"Whiskey River" is a song co-written and recorded by American country music singer Johnny Bush. He released the song in 1972 through RCA Victor and included it
on his album "Whiskey River". Bush later re-recorded the song in 1981 and released it through the Delta label, with "When My Conscience Hurts the Most" on the
b-side.
</item 38>

<item 39>
Give My Love to Rose
Give My Love to Rose is a country song by Johnny Cash, which he recorded together with the Tennessee Two at Sun Records under the production of Sam Phillips in
1957. The song was released in August of the same year as the B - side of the single ``Home of the Blues ''(Sun 279), which reached No. 3 in the Country Jockey
charts and No. 5 in the Country & Western Chart.`` Give My Love To Rose'' reached No. 13 in the Country & Western Chart.
</item 39>

<item 40>
Lilian Turner
Lilian Turner (21 August 1867 – 25 August 1956), born Lilian Wattnall Burwell, was the elder sister of Ethel Turner and the daughter of Bennett George and Sarah
Jane Burwell. Bennett George Burwell died when Lilian was still a young child, and her mother married a widower, Henry Turner, a year later. Both Lilian and
Ethel would later take their step-father's name for their professional writing careers. Sarah and Henry had a daughter, Jeannie Rose (born 1873), but Henry died
suddenly in 1878. The following year, Sarah took her three daughters to Australia, where she met and married Charles Cope in Sydney.
</item 40>

<item 41>
A Rose for Emily
The story opens with a brief first - person account of the funeral of Emily Grierson, an elderly Southern woman whose funeral is the obligation of their small
town. It then proceeds in a non-linear fashion to the narrator's recollections of Emily's archaic and increasingly strange behavior throughout the years. Emily
is a member of a family of the antebellum Southern aristocracy. After the Civil War, the family falls into hard times. She and her father, the last two of the
clan, continue to live as if in the past; Emily's father refuses for her to marry. Her father dies when Emily is about the age of 30, which takes her by
surprise. She refuses to give up his corpse, and the townspeople write it off as her grieving process. The townspeople pity Emily not only after her father's
death, but also during his life when he would n't let Emily marry.
</item 41>

<item 42>
Spontaneous human combustion
In December 2010, the death of Michael Faherty in County Galway, Ireland, was recorded as ``spontaneous combustion ''by the coroner. The doctor, Ciaran
McLoughlin, made this statement at the inquiry into the death:`` This fire was thoroughly investigated and I'm left with the conclusion that this fits into the
category of spontaneous human combustion, for which there is no adequate explanation.''
</item 42>

<item 43>
Laura Hope Crews
Laura Hope Crews (December 12, 1879 -- November 12, 1942) was a leading actress of the American stage in the first decades of the 20th century who is best
remembered today for her later work as a character actress in motion pictures of the 1930s. Her best - known film role was Aunt Pittypat in Gone with the Wind.
</item 43>

<item 44>
Gerold C. Dunn
Gerold Camarillo Dunn (July 11, 1911 – July 19, 1980) was an American attorney and jurist, who served as an Associate Justice of the California Court of Appeal
for the Second Appellate District in Division 4 from 1968 to 1977 and a Judge of the Los Angeles County Superior Court from 1967 to 1968. Dunn was appointed to
both posts by California Governor Ronald Reagan.
</item 44>

<item 45>
Darlington United Methodist Church
Darlington United Methodist Church is located in Darlington, Maryland. It is a pre Civil War structure, built in 1852, with white siding, large windows, and
many historically original architecture. It is a church within the Baltimore Washington Conference of the United Methodist Church. It is also one of two
churches part of the Darlington Methodist Charge, the other being Dublin United Methodist Church in Street, Maryland. Prior to July 2014, the church shared
pastors with Rock Run United Methodist Church, located in nearby Level, Maryland. There was a third sister church, Thomas Run Church which closed its doors in
1945.
</item 45>

<item 46>
Fire Over England
Fire Over England (aka Gloriana) is a 1937 London Film Productions film drama, notable for providing the first pairing of Laurence Olivier and Vivien Leigh. It
was directed by William K. Howard and written by Clemence Dane from the novel "Fire Over England" by AEW Mason. Leigh's performance in the film helped to
convince David O. Selznick to cast her as Scarlett O'Hara in his production of "Gone with the Wind". The film is an historical drama set during the reign of
Elizabeth I focusing on England's victory over the Spanish Armada.
</item 46>

<item 47>
Fort Washita
Fort Washita is the former United States military post and National Historic Landmark located in Durant, Oklahoma on SH 199. Established in 1842 by General
(later President) Zachary Taylor to protect citizens of the Choctaw and Chickasaw Nations from the Plains Indians it was later abandoned by Federal forces at
the beginning of the American Civil War. Confederate troops held the post until the end of the war when they burned the remaining structures. It was never
reoccupied by the United States military. After years in private hands the Oklahoma Historical Society bought the fort grounds in 1962 and restored the site.
Today the Fort Washita Historic Site and Museum is a tourist attraction and hosts several events throughout the year.
</item 47>

<item 48>
Where the Heart Is (2000 film)
Her estranged mother Mama Lil (Sally Field), visits after seeing her daughter on television, and disappears with the money donated by well - wishers. Sister
Husband arrives and offers to take in Novalee and Americus. Three years later, Novalee becomes a photographer with the help of Moses. When a tornado blows
through Sequoyah, Sister Husband is killed. In her memory, Novalee shoots a picture of Americus and the still - standing buckeye tree amidst the damage from the
storm. After the funeral, Novalee finds out that she is the beneficiary of Sister's estate, totaling around $40,000. Novalee builds a new home for herself and
Americus on Sister's land.
</item 48>

<item 49>
Mary Birdsall
Her Richmond home is a model of progressive architecture as espoused by Catherine Beecher, and is listed on the National Register of Historic Places. Birdsall
died in Philadelphia in 1894 and was interred at Earlham Cemetery in Richmond.
</item 49>

<item 50>
Scarlett O'Hara
Rhett Butler, a wealthy older bachelor and a society pariah, overhears Scarlett express her love to Ashley during a barbecue at Twelve Oaks, the Wilkes' estate.
Rhett admires Scarlett's willfulness and her departure from accepted propriety as well as her beauty. He pursues Scarlett, but is aware of her impetuousness,
childish spite, and her fixation on Ashley. He assists Scarlett in defiance of proper Victorian mourning customs when her husband, Charles Hamilton, dies in a
training camp, and Rhett encourages her hoydenish behavior (by antebellum custom) in Atlanta society. Scarlett, privately chafing from the strict rules of
polite society, finds friendship with Rhett liberating.
</item 50>

<item 51>
Arcadia, Tennessee
Arcadia is an unincorporated community located in Sullivan County, Tennessee, just outside Kingsport's eastern city limits. Arcadia, originally known as the
Reedy Creek Settlement, was one of the earliest settlements in present-day Tennessee. Daniel Boone's Wilderness Road ran through this community in 1775. Arcadia
is listed in the National Register of Historical Places which includes the Thomas Fain Plantation. Thomas Fain named his plantation "Arcadia" to which the
surrounding community became known. Arcadia is part of the Kingsport–Bristol (TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the
Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the Tri-Cities region.
</item 51>

<item 52>
Denny P. Hadley House
The Denny P. Hadley House is a property in Brentwood, Tennessee, United States, that dates from c.1840 and that was listed on the National Register of Historic
Places in 1988. It has also been known as Green Pastures and as Hadleywood.
</item 52>

<item 53>
List of American Horror Story: Roanoke characters
He offers to bring Lee to her daughter, but only for $25,000, causing an enraged Matt evicts him from their property, accusing him of being a fraud. In an
attempt to prove he is n't, he displays knowledge of Lee's oldest daughter, Emily. Lee continues to seek his services, and has him negotiate the return of
Flora. He makes a deal with the Butcher that Flora will be returned if they move out of the house. While taking an Uber back to his hotel, he sees Flora run
across the road. He abandons the Uber and pursues her in the woods, but is captured by the Butcher and her acolytes, and is killed and disemboweled for their
first sacrifice.
</item 53>

<item 54>
To Kill a Mockingbird
Born in 1926, Harper Lee grew up in the Southern town of Monroeville, Alabama, where she became close friends with soon-to-be famous writer Truman Capote. She
attended Huntingdon College in Montgomery (1944–45), and then studied law at the University of Alabama (1945–49). While attending college, she wrote for campus
literary magazines: Huntress at Huntingdon and the humor magazine Rammer Jammer at the University of Alabama. At both colleges, she wrote short stories and
other works about racial injustice, a rarely mentioned topic on such campuses at the time. In 1950, Lee moved to New York City, where she worked as a
reservation clerk for British Overseas Airways Corporation; there, she began writing a collection of essays and short stories about people in Monroeville.
Hoping to be published, Lee presented her writing in 1957 to a literary agent recommended by Capote. An editor at J. B. Lippincott , who bought the manuscript,
advised her to quit the airline and concentrate on writing. Donations from friends allowed her to write uninterrupted for a year.
</item 54>

<item 55>
Scarlett O'Hara
Scarlett O'Hara Scarlett O'Hara as portrayed by Vivien Leigh in the 1939 film adaptation of Gone with the Wind First appearance Gone with the Wind Created by
Margaret Mitchell Portrayed by Vivien Leigh (Gone with the Wind) Joanne Whalley (Scarlett) Information Full name Katie Scarlett O'Hara Gender Female Family
Gerald O'Hara (father, deceased) Ellen Robillard O'Hara (mother, deceased) Susan Elinor ``Suellen ''O'Hara Benteen (sister) Caroline Irene`` Carreen'' O'Hara
(sister) Gerald O'Hara Jr. (name of 3 brothers, all deceased) Spouse (s) Charles Hamilton (1st; deceased) Frank Kennedy (2nd; deceased) Rhett Butler (3rd)
Children Wade Hampton Hamilton (son with Charles) Ella Lorena Kennedy (daughter with Frank) Eugenie Victoria ``Bonnie Blue ''Butler (daughter with Rhett;
deceased) Katie Colum`` Cat'' Butler (daughter with Rhett in Scarlett) Relatives Langston Butler (father - in - law named in Scarlett;
</item 55>

<item 56>
A River Runs Through It (film)
Soon after the fishing excursion, Norman is again contacted by the police. They tell him that Paul has been found beaten to death in an alley, and that all the
bones in his right hand have also been broken. Norman goes home and tells his parents the sad news. The story then jumps ahead a few years to a sermon being
given by John with Mrs. Maclean, Norman, Jessie and their two children in attendance. The narrator mentions that John dies soon after this sermon. The last
scene is of Norman as an old man, back in the Montana river where he used to fish with his family many years before. He mentions that nearly everyone from his
youth is dead, including Jessie, and that he is haunted by waters.
</item 56>

<item 57>
Crumbling Idols
Crumbling Idols is a collection of 12 essays written and completed by Hamlin Garland in 1894. Garland was one of the most prominent American authors of the
early 20th century, and contributed heavily to the literary movement known as American Realism. His work, "Crumbling Idols", expresses his views and manifesto
as a veritist (realist) artist. In it, he repeatedly emphasizes the importance of a uniquely American literature, one that breaks away from tradition and the
past and focuses on the present in order to depict reality through the artists own eyes.
</item 57>

<item 58>
Parker F. Dunn
Parker F. Dunn (August 8, 1890 – October 23, 1918) was an American soldier serving in the United States Army during World War I who received the Medal of Honor
for bravery.
</item 58>

<item 59>
Texar's Revenge, or, North Against South
Texar's Revenge, or, North Against South () is the full title of the English translation of the novel written by the French science-fiction author Jules Verne,
and centers on the story of James Burbank, an antislavery northerner living near Jacksonville, Florida, and Texar, a pro-slavery southerner who holds a vendetta
against Burbank. Originally published in France in 1887, the book received a tepid reaction upon its release in the United States, partly because of Verne's
inexpertise regarding some details of the American Civil War, and has since fallen into obscurity compared to many of Verne's other works.
</item 59>

<item 60>
Gone with the Wind (film)
Cinematographer Lee Garmes began the production, but on March 11, 1939 -- after a month of shooting footage that Selznick and his associates regarded as ``too
dark ''-- was replaced with Ernest Haller, working with Technicolor cinematographer Ray Rennahan. Garmes completed the first third of the film -- mostly
everything prior to Melanie having the baby -- but did not receive a credit. Most of the filming was done on`` the back forty'' of Selznick International with
all the location scenes being photographed in California, mostly in Los Angeles County or neighboring Ventura County. Tara, the fictional Southern plantation
house, existed only as a plywood and papier - mâché facade built on the Selznick studio lot. For the burning of Atlanta, new false facades were built in front
of the Selznick backlot's many old abandoned sets, and Selznick himself operated the controls for the explosives that burned them down. Sources at the time put
the estimated production costs at $3.85 million, making it the second most expensive film made up to that point, with only Ben - Hur (1925) having cost more.
</item 60>

<item 61>
Atlanta in the American Civil War
In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the
scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro.
On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public
buildings and possible Confederate assets destroyed.
</item 61>

<item 62>
The Storm (short story)
``The Storm ''is a short story written by American writer Kate Chopin in 1898. The setting of the story takes place during the 19th Century somewhere in the
south where storms are frequent and dangerous. It did not appear in print in Chopin's lifetime, but it was published in The Complete Works of Kate Chopin in
1969. This story is the sequel to Chopin's`` At the 'Cadian Ball''.
</item 62>

<item 63>
The Dukes of Hazzard (film)
After retrieving the General Lee before Rosco can, the Dukes go to Atlanta to visit a local university geology lab, meeting up with Katie - Lynn Johnson (Nikki
Griffin), a Hazzard county girl and the Dukes' love interest, and her Australian roommate Annette (Jacqui Maxwell). At the lab, they discover Boss Hogg's
intentions of turning the county into a strip coalmine. They are later arrested by Atlanta Police after running from campus police. Back in Hazzard, Daisy
learns, with the help of Sheriff Deputy Enos Strate (Michael Weston), that Billy Prickett has been hired by Boss Hogg to participate in the Rally as a ringer.
Boss Hogg then heads to Atlanta where he informs the Duke boys, in lock - up, that they are too late to stop him and reveals that the vote on Hogg's proposition
is at the same time as the rally, explaining Billy Prickett's involvement. During a transfer from detainment, Daisy helps the boys escape from the patrol car
and they speed home to try to inform the townsfolk, escaping Atlanta Police, and the Georgia State Patrol after Bo out - maneuvers the city cops.
</item 63>

<item 64>
Bartholomew Dillon
Sir Bartholomew Dillon (died 1533) was a leading Irish judge of the sixteenth century who held the offices of Chief Baron of the Irish Exchequer and Chief
Justice of the King's Bench in Ireland.
</item 64>

<item 65>
G. Homer Durham
George Homer Durham (February 4, 1911 – January 10, 1985) was an American academic administrator and was a general authority of The Church of Jesus Christ of
Latter-day Saints (LDS Church) from 1977 until his death.
</item 65>

<item 66>
Frank Boyden
Frank Boyden attended Amherst College, and graduated with the class of 1902. Soon after graduation Boyden secured a position as headmaster of Deerfield Academy,
at that time a public school, largely financed by the town of Deerfield, with an enrollment of fourteen boys and girls. Boyden's style of leadership was
characterized by strong personal relations with the boys, largely built through competitive sports teams. His mentorship of students became the characteristic
elan of the school. Boyden kept his desk in the hallway of the Main Building so as to keep the pulse of the school. As headmaster, he became known for taking in
students who had been expelled from other schools. Boyden, who had seen his work at the school as a steppingstone to law school, remained the school's
headmaster for sixty-six years. Through the years Deerfield joined the ranks of elite private schools such as Exeter and Andover.
</item 66>

<item 67>
Ellen Dickson
Ellen Dickson (18194 July 1878) was an English composer who also used the pseudonym Dolores Dickson. She was born in Woolwich, England and died in Lyndhurst,
England.
</item 67>

<item 68>
Loew's Grand Theatre
Loew's Grand Theater, originally DeGive's Grand Opera House, was a movie theater at the corner of Peachtree and Forsyth Streets in downtown Atlanta, Georgia, in
the United States. It was most famous as the site of the 1939 premiere of "Gone with the Wind", which was attended by the stars of the film, except for the
African Americans who appeared in it, who were also excluded from the souvenir program. (They were to be segregated and be in the "colored-only" regions if they
were to be present in the theaters at all.)
</item 68>

<item 69>
Million Dollar Baby
Clint Eastwood as Frankie Dunn, a gruff but well - meaning elderly boxing trainer. Hilary Swank as Mary Margaret ``Maggie ''Fitzgerald, a determined, aspiring
boxer trained up by Frankie Dunn. Morgan Freeman as Eddie`` Scrap - Iron'' Dupris, Dunn's gym assistant; an elderly former boxer, he was blinded in one eye in
his 109th, and last, fight. Jay Baruchel as Dangerous Dillard Fighting Flippo Bam - Bam Barch or ``Danger '', a simple - minded would - be boxer. Mike Colter
as`` Big'' Willie Little, a boxer whom Dunn has trained for years. Lucia Rijker as Billie ``The Blue Bear ''Osterman, a vicious, ex-prostitute boxer. Brían F.
O'Byrne as Father Horvak, the priest of the church which Dunn attends, who can not stand Dunn. Anthony Mackie as Shawrelle Berry, an overzealous boxer and
frequent tenant of Dunn's gym. Margo Martindale as Earline Fitzgerald, Maggie's selfish mother.
</item 69>

<item 70>
Charles Chauncey Burr
Charles Chauncey Burr (1817–1883) was an American journalist, author, and publisher. A native of Maine, he became an intimate friend of Edgar Allan Poe and his
family, and published a number of magazines and newspapers.
</item 70>

<item 71>
Downton Abbey
The series, set in the fictional Yorkshire country estate of Downton Abbey between 1912 and 1926, depicts the lives of the aristocratic Crawley family and their
domestic servants in the post-Edwardian era -- with the great events in history having an effect on their lives and on the British social hierarchy. Events
depicted throughout the series include news of the sinking of the RMS Titanic in the first series; the outbreak of the First World War, the Spanish influenza
pandemic, and the Marconi scandal in the second series; the Irish War of Independence leading to the formation of the Irish Free State in the third series; the
Teapot Dome scandal in the fourth series; and the British general election of 1923, the Jallianwala Bagh massacre, and the Beer Hall Putsch in the fifth series.
The sixth and final series introduces the rise of the working class during the interwar period and hints towards the eventual decline of the British
aristocracy.
</item 71>

<item 72>
Two-Fisted Gentleman
Two-Fisted Gentleman is a 1936 American drama film directed by Gordon Wiles and starring James Dunn, June Clayworth and George McKay.
</item 72>

<item 73>
Vivien Leigh
Vivien Leigh (born Vivian Mary Hartley, and also known as Lady Olivier after 1947; 5 November 1913 -- 8 July 1967) was an English stage and film actress. She
won two Academy Awards for Best Actress for her iconic performances as Scarlett O'Hara in Gone with the Wind (1939) and Blanche DuBois in the film version of A
Streetcar Named Desire (1951), a role she had also played on stage in London's West End in 1949. She also won a Tony Award for her work in the Broadway musical
version of Tovarich (1963).
</item 73>

<item 74>
Only When I Love
"Only When I Love" is a song co-written and recorded by American country music artist Holly Dunn. It was released in August 1987 as the second single from the
album "Cornerstone". The song reached #4 on the "Billboard" Hot Country Singles & Tracks chart. It was written by Dunn, Tom Shapiro and Chris Waters.
</item 74>

<item 75>
What Would Your Memories Do
"What Would Your Memories Do" is a song written by Dean Dillon and Hank Cochran, and recorded by American country music artist Vern Gosdin. It was released in
July 1984 as the second single from his album "There Is a Season". The song peaked at number 10 on the "Billboard" Hot Country Singles chart.
</item 75>

<item 76>
George Crockett Strong
George Crockett Strong (October 16, 1832 – July 30, 1863) was a Union brigadier general in the American Civil War.
</item 76>

<item 77>
Vestal Goodman
Vestal Goodman died at the age 74 of complications from influenza while on Christmas vacation in Florida with her family. She died in the ambulance on the way
to the hospital in Celebration, Florida. Her son Rick said it was very appropriate for her death that it would happen in a place called Celebration.
</item 77>

<item 78>
Gone with the Wind (film)
Gone with the Wind is a 1939 American epic historical romance film adapted from Margaret Mitchell's 1936 novel of the same name. The film was produced by David
O. Selznick of Selznick International Pictures and directed by Victor Fleming. Set in the American South against the backdrop of the American Civil War and
Reconstruction era, the film tells the story of Scarlett O'Hara, the strong - willed daughter of a Georgia plantation owner, from her romantic pursuit of Ashley
Wilkes, who is married to his cousin, Melanie Hamilton, to her marriage to Rhett Butler. The leading roles are portrayed by Vivien Leigh (Scarlett), Clark Gable
(Rhett), Leslie Howard (Ashley), and Olivia de Havilland (Melanie).
</item 78>

<item 79>
The Devil Went Down to Georgia
``The Devil Went Down to Georgia ''Single by Charlie Daniels from the album Million Mile Reflections B - side`` Rainbow Ride'' Released May 21, 1979 Genre
Bluegrass, country, country rock Length 3: 34 Label Epic Songwriter (s) Charlie Daniels Tom Crain ``Taz ''DiGregorio Fred Edwards Charles Hayward James W.
Marshall Producer (s) John Boylan Charlie Daniels singles chronology`` Trudy'' (1978) ``The Devil Went Down to Georgia ''(1979)`` Mississippi'' (1979) ``Trudy
''(1978)`` The Devil Went Down to Georgia'' (1979) ``Mississippi ''(1979)
</item 79>

<item 80>
Melanie Hamilton
Melanie Hamilton Wilkes is a fictional character first appearing in the novel "Gone with the Wind" by Margaret Mitchell. In the 1939 film she was portrayed by
Olivia de Havilland. Melanie is Scarlett O'Hara's sister-in-law and eventually her best friend.
</item 80>

<item 81>
Modern display of the Confederate battle flag
The Confederate battle flag was raised over the State House on April 11, 1961 at the request of Representative John May, ostensibly as a part of opening
celebrations of the Confederate War Centennial, according to Dr. Daniel Hollis, an appointed member of the centennial commission. Many historians point out that
the appearance of the flag likely had a more nefarious purpose: to symbolize Southern defiance in the face of a burgeoning Civil Rights Movement. In March 1962,
lawmakers passed a resolution directing the flag be flown over the State House. As Time magazine later noted, the move was ``a states' - rights rebuff to
desegregation. ''
</item 81>

<item 82>
Where Dead Voices Gather
Where Dead Voices Gather is a book by Nick Tosches. It is, in part, a biography of Emmett Miller, one of the last minstrel singers. Just as importantly, it
depicts Tosches' search for information about Miller, about whom he initially wrote in his book "Country: The Twisted Roots of Rock and Roll". It is also a
study of minstrelsy and its connection to American folk music, country music, the blues and ultimately, rock and roll. In that way, it is a companion volume to
his other books of music journalism, "Country" and "Unsung Heroes of Rock N' Roll".
</item 82>

<item 83>
Mississippi Joe Callicott
Callicott was born in Nesbit, Mississippi, United States. In 1929 he played second guitar in Garfield Akers' duet recording, "Cottonfield Blues". His "Love Me
Baby Blues" has been covered by various artists, e.g. (under the title of "France Chance") by Ry Cooder. Arhoolie Records recorded Callicott commercially in the
mid-1960s. Some of his 1967 recordings (recorded by the music historian, George Mitchell) were re-released in 2003, on the Fat Possum record label. His best
known recordings are "Great Long Ways From Home" and "Hoist Your Window and Let Your Curtain Down". Callicott also recorded, as noted by one music journalist,
"his lilting "Fare Thee Well Blues.""
</item 83>

<item 84>
Sarah Burney
Sarah Harriet Burney (29 August 1772 – 8 February 1844) was an English novelist, the daughter of musicologist and composer Charles Burney, and half-sister of
the novelist and diarist Frances Burney (Madame d'Arblay). She had some intermittent success with her novels.
</item 84>

<item 85>
Military history of the United States
Sectional tensions had long existed between the states located north of the Mason–Dixon line and those south of it, primarily centered on the "peculiar
institution" of slavery and the ability of states to overrule the decisions of the national government. During the 1840s and 1850s, conflicts between the two
sides became progressively more violent. After the election of Abraham Lincoln in 1860 (who southerners thought would work to end slavery) states in the South
seceded from the United States, beginning with South Carolina in late 1860. On April 12, 1861, forces of the South (known as the Confederate States of America
or simply the Confederacy) opened fire on Fort Sumter, whose garrison was loyal to the Union.
</item 85>

<item 86>
John Breathitt
John Breathitt (September 9, 1786 – February 21, 1834) was the 11th Governor of Kentucky. He was the first Democrat to hold this office and was the second
Kentucky governor to die in office. Shortly after his death, Breathitt County, Kentucky was created and named in his honor.
</item 86>

<item 87>
Sarah Osborne
All three women were considered social outcasts, albeit for different reasons. Tituba was an enslaved woman for Samuel Parris and his family; she and Sarah Good
were both poor women, whereas Osborne was not. Osborne had not attended church in almost three years due to a long illness, and was still dealing with legal
issues with the Putnam family. The accusations against Osborne likely were the product of powerful suggestions from the Putnam family. The warrant for Sarah
Osborne's arrest was written for March 1, 1692. She was to be placed in the Boston jails for the duration of her examinations and trials and was sent to Boston
along with Tituba and Sarah Good on March 7th, 1692. During her examinations, she claimed she was innocent and denied being involved with evil spirits or
hurting the children. She did not confess, nor did she accuse anyone else. This contrasts Tituba's account, who confessed to witchcraft and claimed that Osborne
and Sarah Good participated in witchcraft with her. Osborne died in jail on May 10, 1692, believed to have been 49 years of age.
</item 87>

<item 88>
The Apple Dumpling Gang
The Apple Dumpling Gang is a 1971 novel by Jack Bickham, about a group of orphaned children during the California gold rush. They encounter a gambler who
reluctantly helps them, as well as a pair of hapless robbers who are after the gold the children have found.
</item 88>

<item 89>
Daniel Dunklin
Daniel Dunklin (January 14, 1790 – August 25, 1844) was the fifth Governor of Missouri, serving from 1832 to 1836. He also served as the state's third
Lieutenant Governor. Dunklin is considered the "Father of Public Schools" in Missouri. Dunklin was also the father-in-law of Missouri Lieutenant Governor
Franklin Cannon. Dunklin County, in the Missouri bootheel, is named so in his honor.
</item 89>

<item 90>
South Bronx
The phrase ``The Bronx is burning, ''attributed to Howard Cosell during Game 2 of the 1977 World Series featuring the New York Yankees and Los Angeles Dodgers,
refers to the arson epidemic caused by the total economic collapse of the South Bronx during the 1970s. During the game, as ABC switched to a generic helicopter
shot of the exterior of Yankee Stadium, an uncontrolled fire could clearly be seen burning in the ravaged South Bronx surrounding the park, leading Cosell to
intone,`` There it is, ladies and gentlemen, the Bronx is burning.''
</item 90>

<item 91>
State Line Mob
The State Line Mob was an association of criminal elements that operated in the 1950s and 1960s at the Mississippi–Tennessee state line in Alcorn County,
Mississippi, and McNairy County, Tennessee, along U.S. Route 45. The State Line Mob was involved in bootlegging, gambling, prostitution, tourist fleecing,
robbery, and murder. A few of the members were from Phenix City, Alabama, having been displaced from that town when martial law was declared by the Governor and
the Alabama National Guard attempted to clean the town up.
</item 91>

<item 92>
Scott Cooley
Scott Cooley (1845 – June 1876) was an Old West Texas Ranger and later outlaw, best known for his association with gunman Johnny Ringo.
</item 92>

<item 93>
Joseph Alsop
He was at work on a memoir when he died at his home in the Georgetown section of Washington, D.C., on August 28, 1989. He is buried at Indian Hill Cemetery,
Middletown, Connecticut. The memoir was published posthumously as "I've Seen the Best of It".
</item 93>

<item 94>
Warren Hill (murderer)
Warren Hill (June 1960 – January 27, 2015) was a prisoner executed in Georgia in the United States. Hill was originally sentenced to life imprisonment for
shooting and killing his girlfriend, Myra Wright, in 1985. He was subsequently sentenced to death for killing his cellmate, Joseph Handspike. In 1990 Hill
killed Handspike in their cell by bludgeoning him to death with a wooden board studded with nails.
</item 94>

<item 95>
Ona Munson
Ona Munson (born Owena Wolcott; June 16, 1903 -- February 11, 1955) was an American actress perhaps best known for her portrayal of madam Belle Watling in Gone
with the Wind (1939).
</item 95>

<item 96>
The Chisholms
"The Chisholms" is akin to the unsuccessful 1977 NBC venture, "The Oregon Trail". In that series, Rod Taylor's character of Evan Thorpe, a widowed father,
leaves Illinois in 1842 to seek a new life for his three children in Oregon.
</item 96>

<item 97>
Velma Dunn
Velma Clancy Dunn (later "Ploessel", October 9, 1918 – May 8, 2007) was an American diver who competed in the 1936 Summer Olympics.
</item 97>

<item 98>
Meditations in an Emergency
In the season's first episode, ``For Those Who Think Young, ''the book is read by an unknown character in a bar and later by the show's main character, Don
Draper. At the conclusion of the episode, a passage from the fourth section of the poem`` Mayakovsky'' is read as Draper inscribes the book to a then - unknown
recipient with the message, ``Made me think of you - D '', and subsequently places the book in an envelope and drops it in the mailbox. In the season's 12th
episode,`` The Mountain King'', Draper, visiting California on business, visits Anna Draper and finds the book he sent on her bookshelf -- revealing that she
was the previously unknown recipient. Episode 13, ``Meditations in an Emergency '', is set at the time of the Cuban Missile Crisis and takes its title directly
from O'Hara's book.
</item 98>

<item 99>
Hazel Miner
After her death, she became a national American heroine. Her actions were celebrated in a folk ballad and were published in many newspaper and magazine articles
in the subsequent decades.
</item 99>

<item 100>
Raymond Carver
Carver was born in Clatskanie, Oregon, a mill town on the Columbia River, and grew up in Yakima, Washington, the son of Ella Beatrice (née Casey) and Clevie
Raymond Carver. His father, a sawmill worker from Arkansas, was a fisherman and heavy drinker. Carver's mother worked on and off as a waitress and a retail
clerk. His brother, James Franklin Carver, was born in 1943.
</item 100>
=== END ITEM id=ea695d1ce94265d5 ===
