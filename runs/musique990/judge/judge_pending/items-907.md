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

=== ITEM id=b50e11f25fa48f42 ===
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
Charles Chauncey Burr
Charles Chauncey Burr (1817–1883) was an American journalist, author, and publisher. A native of Maine, he became an intimate friend of Edgar Allan Poe and his
family, and published a number of magazines and newspapers.
</item 1>

<item 2>
Gone with the Wind (film)
Cinematographer Lee Garmes began the production, but on March 11, 1939 -- after a month of shooting footage that Selznick and his associates regarded as ``too
dark ''-- was replaced with Ernest Haller, working with Technicolor cinematographer Ray Rennahan. Garmes completed the first third of the film -- mostly
everything prior to Melanie having the baby -- but did not receive a credit. Most of the filming was done on`` the back forty'' of Selznick International with
all the location scenes being photographed in California, mostly in Los Angeles County or neighboring Ventura County. Tara, the fictional Southern plantation
house, existed only as a plywood and papier - mâché facade built on the Selznick studio lot. For the burning of Atlanta, new false facades were built in front
of the Selznick backlot's many old abandoned sets, and Selznick himself operated the controls for the explosives that burned them down. Sources at the time put
the estimated production costs at $3.85 million, making it the second most expensive film made up to that point, with only Ben - Hur (1925) having cost more.
</item 2>

<item 3>
Gone with the Wind (film)
Gone with the Wind is a 1939 American epic historical romance film, adapted from Margaret Mitchell's 1936 novel of the same name. The film was produced by David
O. Selznick of Selznick International Pictures and directed by Victor Fleming. Set in the American South against the backdrop of the American Civil War and the
Reconstruction era, the film tells the story of Scarlett O'Hara, the strong - willed daughter of a Georgia plantation owner. It follows her romantic pursuit of
Ashley Wilkes, who is married to his cousin, Melanie Hamilton, and her subsequent marriage to Rhett Butler. The leading roles are played by Vivien Leigh
(Scarlett), Clark Gable (Rhett), Leslie Howard (Ashley), and Olivia de Havilland (Melanie).
</item 3>

<item 4>
Alamo, Tennessee
Alamo is a town in Crockett County, Tennessee. Its population was 2,461 at the time of the 2010 U.S. Census. Alamo, for historical reasons, is the county seat
of Crockett County (see Davy Crockett and the Alamo). Alamo is located in the central part of West Tennessee, about 30 miles from the Mississippi River.
</item 4>

<item 5>
A Rose for Emily
The story opens with a brief first - person account of the funeral of Emily Grierson, an elderly Southern woman whose funeral is the obligation of their small
town. It then proceeds in a non-linear fashion to the narrator's recollections of Emily's archaic and increasingly strange behavior throughout the years. Emily
is a member of a family of the antebellum Southern aristocracy. After the Civil War, the family falls into hard times. She and her father, the last two of the
clan, continue to live as if in the past; Emily's father refuses for her to marry. Her father dies when Emily is about the age of 30, which takes her by
surprise. She refuses to give up his corpse, and the townspeople write it off as her grieving process. The townspeople pity Emily not only after her father's
death, but also during his life when he would n't let Emily marry.
</item 5>

<item 6>
I Sang Dixie
"I Sang Dixie" is a song written and recorded by American country music artist Dwight Yoakam. It was released in October 1988 as the second single from his
album "Buenas Noches from a Lonely Room". In 1989, "I Sang Dixie" went to number one on the US Country chart.
</item 6>

<item 7>
Ellen Dickson
Ellen Dickson (18194 July 1878) was an English composer who also used the pseudonym Dolores Dickson. She was born in Woolwich, England and died in Lyndhurst,
England.
</item 7>

<item 8>
Where Dead Voices Gather
Where Dead Voices Gather is a book by Nick Tosches. It is, in part, a biography of Emmett Miller, one of the last minstrel singers. Just as importantly, it
depicts Tosches' search for information about Miller, about whom he initially wrote in his book "Country: The Twisted Roots of Rock and Roll". It is also a
study of minstrelsy and its connection to American folk music, country music, the blues and ultimately, rock and roll. In that way, it is a companion volume to
his other books of music journalism, "Country" and "Unsung Heroes of Rock N' Roll".
</item 8>

<item 9>
Scarlett O'Hara
Rhett Butler, a wealthy older bachelor and a society pariah, overhears Scarlett express her love to Ashley during a barbecue at Twelve Oaks, the Wilkes' estate.
Rhett admires Scarlett's willfulness and her departure from accepted propriety as well as her beauty. He pursues Scarlett, but is aware of her impetuousness,
childish spite, and her fixation on Ashley. He assists Scarlett in defiance of proper Victorian mourning customs when her husband, Charles Hamilton, dies in a
training camp, and Rhett encourages her hoydenish behavior (by antebellum custom) in Atlanta society. Scarlett, privately chafing from the strict rules of
polite society, finds friendship with Rhett liberating.
</item 9>

<item 10>
Stephen Dunn (sound engineer)
Stephen Dunn (December 26, 1894 – February 3, 1980) was an American sound engineer. He won two Academy Awards in the category Best Sound Recording and was
nominated twice more in the same category.
</item 10>

<item 11>
List of American Horror Story: Roanoke characters
He offers to bring Lee to her daughter, but only for $25,000, causing an enraged Matt evicts him from their property, accusing him of being a fraud. In an
attempt to prove he is n't, he displays knowledge of Lee's oldest daughter, Emily. Lee continues to seek his services, and has him negotiate the return of
Flora. He makes a deal with the Butcher that Flora will be returned if they move out of the house. While taking an Uber back to his hotel, he sees Flora run
across the road. He abandons the Uber and pursues her in the woods, but is captured by the Butcher and her acolytes, and is killed and disemboweled for their
first sacrifice.
</item 11>

<item 12>
Give My Love to Rose
Give My Love to Rose is a country song by Johnny Cash, which he recorded together with the Tennessee Two at Sun Records under the production of Sam Phillips in
1957. The song was released in August of the same year as the B - side of the single ``Home of the Blues ''(Sun 279), which reached No. 3 in the Country Jockey
charts and No. 5 in the Country & Western Chart.`` Give My Love To Rose'' reached No. 13 in the Country & Western Chart.
</item 12>

<item 13>
State Line Mob
The State Line Mob was an association of criminal elements that operated in the 1950s and 1960s at the Mississippi–Tennessee state line in Alcorn County,
Mississippi, and McNairy County, Tennessee, along U.S. Route 45. The State Line Mob was involved in bootlegging, gambling, prostitution, tourist fleecing,
robbery, and murder. A few of the members were from Phenix City, Alabama, having been displaced from that town when martial law was declared by the Governor and
the Alabama National Guard attempted to clean the town up.
</item 13>

<item 14>
Scarlett O'Hara
Scarlett O'Hara Scarlett O'Hara as portrayed by Vivien Leigh in the 1939 film adaptation of Gone with the Wind First appearance Gone with the Wind Created by
Margaret Mitchell Portrayed by Vivien Leigh (Gone with the Wind) Joanne Whalley (Scarlett) Information Full name Katie Scarlett O'Hara Gender Female Family
Gerald O'Hara (father, deceased) Ellen Robillard O'Hara (mother, deceased) Susan Elinor ``Suellen ''O'Hara Benteen (sister) Caroline Irene`` Carreen'' O'Hara
(sister) Gerald O'Hara Jr. (name of 3 brothers, all deceased) Spouse (s) Charles Hamilton (1st; deceased) Frank Kennedy (2nd; deceased) Rhett Butler (3rd)
Children Wade Hampton Hamilton (son with Charles) Ella Lorena Kennedy (daughter with Frank) Eugenie Victoria ``Bonnie Blue ''Butler (daughter with Rhett;
deceased) Katie Colum`` Cat'' Butler (daughter with Rhett in Scarlett) Relatives Langston Butler (father - in - law named in Scarlett;
</item 14>

<item 15>
Old Sparky
It was the sole means of execution in Florida from 1924 until 2000, when the Florida State Legislature, under pressure from the U.S. Supreme Court, signed
lethal injection into law. Although no one has been executed in this manner since 1999, prisoners awaiting execution on Florida's death row may still be
electrocuted at their request. It is currently located in Florida State Prison on the outskirts of Starke. It was notorious for frequent malfunctions in the
1990s, namely in the cases of Jesse Tafero (executed May 4, 1990), Pedro Medina (executed March 25, 1997) and Allen Lee Davis (executed July 8, 1999).
Reportedly, six - inch flames shot out of Tafero's head and 12 - inch flames shot out of Medina's head, raising the question whether use of the electric chair
was cruel and unusual punishment. After the Medina execution, Florida Attorney General Bob Butterworth commented, ``People who wish to commit murder, they'd
better not do it in the state of Florida because we may have a problem with the electric chair. ''
</item 15>

<item 16>
Col. Crawford Burn Site Monument
The Colonel Crawford Burn Site Monument is a war monument in rural Wyandot County, Ohio, United States. Placed in the 1870s, it commemorates the death by
burning of Colonel William Crawford during the concluding years of the American Revolution. The stone monument itself was long the subject of local interest,
and it has been named a historic site.
</item 16>

<item 17>
Fire Over England
Fire Over England (aka Gloriana) is a 1937 London Film Productions film drama, notable for providing the first pairing of Laurence Olivier and Vivien Leigh. It
was directed by William K. Howard and written by Clemence Dane from the novel "Fire Over England" by AEW Mason. Leigh's performance in the film helped to
convince David O. Selznick to cast her as Scarlett O'Hara in his production of "Gone with the Wind". The film is an historical drama set during the reign of
Elizabeth I focusing on England's victory over the Spanish Armada.
</item 17>

<item 18>
South Bronx
The phrase ``The Bronx is burning, ''attributed to Howard Cosell during Game 2 of the 1977 World Series featuring the New York Yankees and Los Angeles Dodgers,
refers to the arson epidemic caused by the total economic collapse of the South Bronx during the 1970s. During the game, as ABC switched to a generic helicopter
shot of the exterior of Yankee Stadium, an uncontrolled fire could clearly be seen burning in the ravaged South Bronx surrounding the park, leading Cosell to
intone,`` There it is, ladies and gentlemen, the Bronx is burning.''
</item 18>

<item 19>
Warren Hill (murderer)
Warren Hill (June 1960 – January 27, 2015) was a prisoner executed in Georgia in the United States. Hill was originally sentenced to life imprisonment for
shooting and killing his girlfriend, Myra Wright, in 1985. He was subsequently sentenced to death for killing his cellmate, Joseph Handspike. In 1990 Hill
killed Handspike in their cell by bludgeoning him to death with a wooden board studded with nails.
</item 19>

<item 20>
Dunn Center, North Dakota
Dunn Center is a city in Dunn County, North Dakota, United States. The population was 146 at the 2010 census. Dunn Center was founded in 1914.
</item 20>

<item 21>
John Doby Kennedy
John Doby Kennedy (January 5, 1840 – April 14, 1896) was a general in the Confederate States Army during the American Civil War, as well as a post-war planter,
attorney, politician, and the 57th Lieutenant Governor of South Carolina serving under Governor Johnson Hagood.
</item 21>

<item 22>
The Other House
The Other House is a novel by Henry James, first published as a serial in the "Illustrated London News" in 1896 and then as a book later the same year. Set in
England, this book is something of an oddity in the James canon for its plot revolving around a murder. The novel was originally planned as a play called "The
Promise". James sketched a scenario for the play in 1893, but it didn't interest theater managers. In 1896 James converted the scenario into "The Other House"
for publication in a popular weekly magazine. He converted the novel back into a play in 1909, but it again failed to be produced.
</item 22>

<item 23>
Benjamin C. Wilder House
The Benjamin C. Wilder House is an historic house at 1267 Main Street (Maine State Route 164) in Washburn, Maine. Built about 1852, it is a well-preserved
example of mid-19th century vernacular architecture in northern Aroostook County, built in the first decade after widespread settlement began of the area. The
house was listed on the National Register of Historic Places in 1987. It is now owned by the local Salmon Brook Historical Society and operated as a historic
house museum.
</item 23>

<item 24>
Margo Burns
Margo Burns is a historian (A.B., Mount Holyoke College, 1980, M.A., University of New Hampshire, 1991) specializing in the Salem witch trials and related
events, especially those in North Andover. She is an Associate Editor and Project Manager of the book "Records of the Salem Witch-Hunt" (Bernard Rosenthal,
Editor, Cambridge University Press, 2009). She resides in New Hampshire.
</item 24>

<item 25>
Dunn Dunn
"Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third
single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
</item 25>

<item 26>
Thomas Clarke Rye
Thomas Clarke Rye (June 2, 1863September 12, 1953) was an American politician who served as Governor of Tennessee from 1915 to 1919. An ardent supporter of
prohibition of alcoholic beverages, he helped reunify the state's Democratic Party, which had been divided over the
</item 26>

<item 27>
G. Homer Durham
George Homer Durham (February 4, 1911 – January 10, 1985) was an American academic administrator and was a general authority of The Church of Jesus Christ of
Latter-day Saints (LDS Church) from 1977 until his death.
</item 27>

<item 28>
Spontaneous human combustion
In December 2010, the death of Michael Faherty in County Galway, Ireland, was recorded as ``spontaneous combustion ''by the coroner. The doctor, Ciaran
McLoughlin, made this statement at the inquiry into the death:`` This fire was thoroughly investigated and I'm left with the conclusion that this fits into the
category of spontaneous human combustion, for which there is no adequate explanation.''
</item 28>

<item 29>
To Kill a Mockingbird
Born in 1926, Harper Lee grew up in the Southern town of Monroeville, Alabama, where she became close friends with soon-to-be famous writer Truman Capote. She
attended Huntingdon College in Montgomery (1944–45), and then studied law at the University of Alabama (1945–49). While attending college, she wrote for campus
literary magazines: Huntress at Huntingdon and the humor magazine Rammer Jammer at the University of Alabama. At both colleges, she wrote short stories and
other works about racial injustice, a rarely mentioned topic on such campuses at the time. In 1950, Lee moved to New York City, where she worked as a
reservation clerk for British Overseas Airways Corporation; there, she began writing a collection of essays and short stories about people in Monroeville.
Hoping to be published, Lee presented her writing in 1957 to a literary agent recommended by Capote. An editor at J. B. Lippincott , who bought the manuscript,
advised her to quit the airline and concentrate on writing. Donations from friends allowed her to write uninterrupted for a year.
</item 29>

<item 30>
Mississippi Joe Callicott
Callicott was born in Nesbit, Mississippi, United States. In 1929 he played second guitar in Garfield Akers' duet recording, "Cottonfield Blues". His "Love Me
Baby Blues" has been covered by various artists, e.g. (under the title of "France Chance") by Ry Cooder. Arhoolie Records recorded Callicott commercially in the
mid-1960s. Some of his 1967 recordings (recorded by the music historian, George Mitchell) were re-released in 2003, on the Fat Possum record label. His best
known recordings are "Great Long Ways From Home" and "Hoist Your Window and Let Your Curtain Down". Callicott also recorded, as noted by one music journalist,
"his lilting "Fare Thee Well Blues.""
</item 30>

<item 31>
Mary Birdsall
Her Richmond home is a model of progressive architecture as espoused by Catherine Beecher, and is listed on the National Register of Historic Places. Birdsall
died in Philadelphia in 1894 and was interred at Earlham Cemetery in Richmond.
</item 31>

<item 32>
List of American Horror Story: Roanoke characters
Cricket Marlowe (portrayed by Leslie Jordan in My Roanoke Nightmare) is a famous medium who assists Lee in finding her lost daughter, Flora. Hailing from New
Orleans, Cricket has assisted on several missing persons cases with the FBI who first discovered his gift when he was nine and found keys for his grandmother.
After intercepting that there was a lost child on Roanoke Island, Cricket arrives at Shelby, Lee, and Matt's home, offering his assistance in the search for
Flora. While Lee initially was n't convinced Cricket could be of any use, she is persuaded of his abilities when he correctly identifies the place in her her
and Lee found Flora when she was hiding, as well as identifying Priscilla, an entity in which Flora had been in contact with, of which nobody knew what it was.
He summons the Butcher to learn of Flora's whereabouts, and is informed that she is being hidden by Priscilla so the Butcher wo n't kill her.
</item 32>

<item 33>
That Ain't No Way to Go
``That Ai n't No Way To Go ''Single by Brooks & Dunn from the album Hard Workin 'Man B - side`` I Ca n't Put Out This Fire'' Released March 28, 1994 Format CD
Single, 7 ''Recorded 1992 -- 1993 Genre Country Length 3: 37 Label Arista 12669 Songwriter (s) Kix Brooks Don Cook Ronnie Dunn Producer (s) Don Cook Scott
Hendricks Brooks & Dunn singles chronology ``Rock My World (Little Country Girl)'' (1993)`` That Ai n't No Way To Go ''(1994) ``She's Not the Cheatin' Kind''
(1994)`` Rock My World (Little Country Girl) ''(1993) ``That Ai n't No Way To Go'' (1994)`` She's Not the Cheatin 'Kind ''(1994)
</item 33>

<item 34>
Ona Munson
Ona Munson (born Owena Wolcott; June 16, 1903 -- February 11, 1955) was an American actress perhaps best known for her portrayal of madam Belle Watling in Gone
with the Wind (1939).
</item 34>

<item 35>
Daniel Dunklin
Daniel Dunklin (January 14, 1790 – August 25, 1844) was the fifth Governor of Missouri, serving from 1832 to 1836. He also served as the state's third
Lieutenant Governor. Dunklin is considered the "Father of Public Schools" in Missouri. Dunklin was also the father-in-law of Missouri Lieutenant Governor
Franklin Cannon. Dunklin County, in the Missouri bootheel, is named so in his honor.
</item 35>

<item 36>
Darlington United Methodist Church
Darlington United Methodist Church is located in Darlington, Maryland. It is a pre Civil War structure, built in 1852, with white siding, large windows, and
many historically original architecture. It is a church within the Baltimore Washington Conference of the United Methodist Church. It is also one of two
churches part of the Darlington Methodist Charge, the other being Dublin United Methodist Church in Street, Maryland. Prior to July 2014, the church shared
pastors with Rock Run United Methodist Church, located in nearby Level, Maryland. There was a third sister church, Thomas Run Church which closed its doors in
1945.
</item 36>

<item 37>
Scarlett O'Hara
deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline
Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal
uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen
(brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman
Catholicism Nationality Confederate, American
</item 37>

<item 38>
The Bronx
Starting in the 1970s, the Bronx often symbolized violence, decay, and urban ruin. The wave of arson in the South Bronx in the 1960s and 1970s inspired the
observation that "The Bronx is burning": in 1974 it was the title of both a New York Times editorial and a BBC documentary film. The line entered the
pop-consciousness with Game Two of the 1977 World Series, when a fire broke out near Yankee Stadium as the team was playing the Los Angeles Dodgers. Numerous
fires had previously broken out in the Bronx prior to this fire. As the fire was captured on live television, announcer Howard Cosell is wrongly remembered to
have said something like, "There it is, ladies and gentlemen: the Bronx is burning". Historians of New York City frequently point to Cosell's remark as an
acknowledgement of both the city and the borough's decline. A new feature-length documentary film by Edwin Pagan called Bronx Burning is in production in 2006,
chronicling what led up to the numerous arson-for-insurance fraud fires of the 1970s in the borough.
</item 38>

<item 39>
Loew's Grand Theatre
Loew's Grand Theater, originally DeGive's Grand Opera House, was a movie theater at the corner of Peachtree and Forsyth Streets in downtown Atlanta, Georgia, in
the United States. It was most famous as the site of the 1939 premiere of "Gone with the Wind", which was attended by the stars of the film, except for the
African Americans who appeared in it, who were also excluded from the souvenir program. (They were to be segregated and be in the "colored-only" regions if they
were to be present in the theaters at all.)
</item 39>

<item 40>
Arcadia, Tennessee
Arcadia is an unincorporated community located in Sullivan County, Tennessee, just outside Kingsport's eastern city limits. Arcadia, originally known as the
Reedy Creek Settlement, was one of the earliest settlements in present-day Tennessee. Daniel Boone's Wilderness Road ran through this community in 1775. Arcadia
is listed in the National Register of Historical Places which includes the Thomas Fain Plantation. Thomas Fain named his plantation "Arcadia" to which the
surrounding community became known. Arcadia is part of the Kingsport–Bristol (TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the
Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the Tri-Cities region.
</item 40>

<item 41>
Parker F. Dunn
Parker F. Dunn (August 8, 1890 – October 23, 1918) was an American soldier serving in the United States Army during World War I who received the Medal of Honor
for bravery.
</item 41>

<item 42>
Ashley Wilkes
Ashley is the man with whom Scarlett O'Hara is obsessed. Gentlemanly yet indecisive, he loves Scarlett, but finds he has more in common with Melanie, his
distant cousin and later his wife. However, he is tormented by his attraction to Scarlett. Unfortunately for him and Scarlett, his failure to deal with his true
feelings for her ruins any chance she has for real happiness with Rhett Butler. Ashley is a complicated character. He is not sympathetic to the cause of the
North. However, he is n't an ardent Confederate patriot, either. What Ashley loves about the South is the serene, peaceful life that he and his dear ones know
at Twelve Oaks and similar plantations. At one point (following the war) he comments to Scarlett that ``had the war not come he would have spent his life
happily buried at Twelve Oaks. ''
</item 42>

<item 43>
Military history of the United States
Sectional tensions had long existed between the states located north of the Mason–Dixon line and those south of it, primarily centered on the "peculiar
institution" of slavery and the ability of states to overrule the decisions of the national government. During the 1840s and 1850s, conflicts between the two
sides became progressively more violent. After the election of Abraham Lincoln in 1860 (who southerners thought would work to end slavery) states in the South
seceded from the United States, beginning with South Carolina in late 1860. On April 12, 1861, forces of the South (known as the Confederate States of America
or simply the Confederacy) opened fire on Fort Sumter, whose garrison was loyal to the Union.
</item 43>

<item 44>
Thomas Mitchell (actor)
Thomas John Mitchell (July 11, 1892 -- December 17, 1962) was an American actor. Among his most famous roles in a long career are those of Gerald O'Hara in Gone
with the Wind, Doc Boone in Stagecoach, Uncle Billy in It's a Wonderful Life and Mayor Jonas Henderson in High Noon. Mitchell was the first male actor to win an
Oscar, an Emmy, and a Tony Award.
</item 44>

<item 45>
Louis F. Burns
Louis Francis Burns (January 2, 1920 – May 20, 2012) (Osage) was an American historian, author, and teacher, a leading expert on the history, mythology and
culture of the Osage Nation. Burns wrote more than a dozen books and scholarly works on the Osage people. In 2002 he was inducted into the Oklahoma Historians
Hall of Fame.
</item 45>

<item 46>
Atlanta in the American Civil War
In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the
scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro.
On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public
buildings and possible Confederate assets destroyed.
</item 46>

<item 47>
Mary Chesnut's Civil War
Mary Chesnut's Civil War is an annotated collection of the diaries of Mary Boykin Chesnut, an upper-class planter who lived in South Carolina during the
American Civil War. The diaries were extensively annotated by historian C. Vann Woodward and published by Yale University Press in 1981. For his work on the
book, Woodward was awarded the 1982 Pulitzer Prize for History.
</item 47>

<item 48>
Gone with the Wind (film)
Gone with the Wind is a 1939 American epic historical romance film adapted from Margaret Mitchell's 1936 novel of the same name. The film was produced by David
O. Selznick of Selznick International Pictures and directed by Victor Fleming. Set in the American South against the backdrop of the American Civil War and
Reconstruction era, the film tells the story of Scarlett O'Hara, the strong - willed daughter of a Georgia plantation owner, from her romantic pursuit of Ashley
Wilkes, who is married to his cousin, Melanie Hamilton, to her marriage to Rhett Butler. The leading roles are portrayed by Vivien Leigh (Scarlett), Clark Gable
(Rhett), Leslie Howard (Ashley), and Olivia de Havilland (Melanie).
</item 48>

<item 49>
George Crockett Strong
George Crockett Strong (October 16, 1832 – July 30, 1863) was a Union brigadier general in the American Civil War.
</item 49>

<item 50>
Fort Washita
Fort Washita is the former United States military post and National Historic Landmark located in Durant, Oklahoma on SH 199. Established in 1842 by General
(later President) Zachary Taylor to protect citizens of the Choctaw and Chickasaw Nations from the Plains Indians it was later abandoned by Federal forces at
the beginning of the American Civil War. Confederate troops held the post until the end of the war when they burned the remaining structures. It was never
reoccupied by the United States military. After years in private hands the Oklahoma Historical Society bought the fort grounds in 1962 and restored the site.
Today the Fort Washita Historic Site and Museum is a tourist attraction and hosts several events throughout the year.
</item 50>
=== END ITEM id=b50e11f25fa48f42 ===
