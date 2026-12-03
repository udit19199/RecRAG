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

This file has 2 items.

=== ITEM id=d75c7ddc7de07c1a ===
Gold sentences and facts:
Sentence 0: The Socialist Party of Oregon in Columbia County, Oregon began around the First Red Scare. The first year (1914) it went mainstream, the Socialist party had 27 more registered members than the Prohibition Party, who were some members of the Suffrage movement. The Socialist party was similar to the Progressive Party in the county, as it tried from the outskirts of government to make change. While Socialism failed its first year, it still received attention from the press who was aware of the October Revolution (1918) in Russia (Now the Soviet Union) by a similarly named government led by Vladimir Lenin.
  Fact 0.0: The Socialist Party of Oregon in Columbia County, Oregon began around the First Red Scare.
  Fact 0.1: The Socialist Party of Oregon went mainstream in its first year, 1914.
  Fact 0.2: In 1914, the Socialist Party had 27 more registered members than the Prohibition Party.
  Fact 0.3: Some members of the Prohibition Party were members of the Suffrage movement.
  Fact 0.4: The Socialist Party in Columbia County was similar to the Progressive Party.
  Fact 0.5: The Socialist Party tried to make change from the outskirts of government.
  Fact 0.6: Socialism failed in its first year.
  Fact 0.7: Despite failing in its first year, Socialism still received attention from the press.
  Fact 0.8: The press was aware of the October Revolution (1918) in Russia (now the Soviet Union).
  Fact 0.9: The October Revolution was associated with a similarly named government led by Vladimir Lenin.
Sentence 1: Coles Creek (also known as Cole's Creek) is a tributary of Fishing Creek, in Columbia County, Pennsylvania and Sullivan County, Pennsylvania, in the United States. It is long and is the first named tributary of Fishing Creek downstream of where East Branch Fishing Creek and West Branch Fishing Creek meet to form Fishing Creek. The creek is on the edge of Columbia County and parts of its watershed are in Luzerne County.
  Fact 1.0: Coles Creek is also known as Cole's Creek.
  Fact 1.1: Coles Creek is a tributary of Fishing Creek.
  Fact 1.2: Coles Creek is in Columbia County, Pennsylvania.
  Fact 1.3: Coles Creek is in Sullivan County, Pennsylvania.
  Fact 1.4: Coles Creek is in the United States.
  Fact 1.5: Coles Creek is the first named tributary of Fishing Creek downstream of where East Branch Fishing Creek and West Branch Fishing Creek meet to form Fishing Creek.
  Fact 1.6: Coles Creek is on the edge of Columbia County.
  Fact 1.7: Parts of the Coles Creek watershed are in Luzerne County.
Sentence 2: Other states with long histories of no death penalty include Wisconsin (the only state with only one execution), Rhode Island (although later reintroduced, it was unused and abolished again), Maine, North Dakota, Minnesota, West Virginia, Iowa, and Vermont. The District of Columbia has also abolished the death penalty; it was last used in 1957. Oregon abolished the death penalty through an overwhelming majority in a 1964 public referendum but reinstated it in a 1984 joint death penalty/life imprisonment referendum by an even higher margin after a similar 1978 referendum succeeded but was not implemented due to judicial rulings.
  Fact 2.0: Wisconsin is a state with a long history of no death penalty.
  Fact 2.1: Wisconsin is the only state with only one execution.
  Fact 2.2: Rhode Island is a state with a long history of no death penalty.
  Fact 2.3: Rhode Island reintroduced the death penalty later, but it was unused and abolished again.
  Fact 2.4: Maine, North Dakota, Minnesota, West Virginia, Iowa, and Vermont are other states with long histories of no death penalty.
  Fact 2.5: The District of Columbia has abolished the death penalty.
  Fact 2.6: The District of Columbia last used the death penalty in 1957.
  Fact 2.7: Oregon abolished the death penalty through an overwhelming majority in a 1964 public referendum.
  Fact 2.8: Oregon reinstated the death penalty in a 1984 joint death penalty/life imprisonment referendum.
  Fact 2.9: The 1984 Oregon reinstatement referendum passed by an even higher margin than the 1964 abolition.
  Fact 2.10: A similar 1978 Oregon referendum succeeded.
  Fact 2.11: The 1978 Oregon referendum was not implemented due to judicial rulings.

Retrieved items:
<item 1>
State Line Mob
The State Line Mob was an association of criminal elements that operated in the 1950s and 1960s at the Mississippi–Tennessee state line in Alcorn County,
Mississippi, and McNairy County, Tennessee, along U.S. Route 45. The State Line Mob was involved in bootlegging, gambling, prostitution, tourist fleecing,
robbery, and murder. A few of the members were from Phenix City, Alabama, having been displaced from that town when martial law was declared by the Governor and
the Alabama National Guard attempted to clean the town up.
</item 1>

<item 2>
Capital punishment in the United States
Capital punishment is a legal penalty in the United States, currently used by 31 states, the federal government, and the military. Its existence can be traced
to the beginning of the American colonies. The United States is the only Western country currently applying the death penalty, one of 54 countries worldwide
applying it, and was the first to develop lethal injection as a method of execution, which has since been adopted by five other countries.
</item 2>

<item 3>
Camp Defiance
The new camp, named Camp Defiance, was established December 17. Camp Defiance was located on the south side of Mine Creek and just barely inside the Kansas
border.
</item 3>

<item 4>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 4>

<item 5>
Natural Dam, Arkansas
Natural Dam is an unincorporated community in Crawford County, Arkansas, United States. Natural Dam is located on Arkansas Highway 59, north-northwest of
Cedarville. Natural Dam has a post office with ZIP code 72948. Lee Creek Bridge, which is listed on the National Register of Historic Places, is located in the
community.
</item 5>

<item 6>
Punishment of the Sons of Corah
The Punishment of the Sons of Corah or Punishment of the Rebels is a fresco by the Italian Renaissance painter Sandro Botticelli, executed in 1480–1482 in the
Sistine Chapel, Rome.
</item 6>

<item 7>
Col. Crawford Burn Site Monument
The Colonel Crawford Burn Site Monument is a war monument in rural Wyandot County, Ohio, United States. Placed in the 1870s, it commemorates the death by
burning of Colonel William Crawford during the concluding years of the American Revolution. The stone monument itself was long the subject of local interest,
and it has been named a historic site.
</item 7>

<item 8>
Gold Creek, Idaho
Gold Creek is an unincorporated community in Shoshone County, Idaho, United States. Gold Creek is located on the St. Joe River southeast of Wallace.
</item 8>

<item 9>
Richard Bowie
Bowie served as chief judge of the Maryland Court of Appeals from 1861 to 1867. In 1863, he was detained by Confederate general J.E.B. Stuart near Rockville,
Maryland, but was released soon thereafter. He later served as chief judge of the sixth judicial circuit of Maryland, and as such also an associate judge of the
court of appeals of Maryland, from November 7, 1871 until his death near Rockville. He is interred in Rockville Cemetery.
</item 9>

<item 10>
Kidnapping of Colleen Stan
In 1996, American rock band Elysian Fields released a song titled ``Jack in the Box ''for their debut studio album, Bleed Your Cedar, which was made available
for purchase that same year. Its lyrical content delves into Stan's experience of being imprisoned by Cameron in the box under the bed he shared with his wife,
and alludes to the power he had over her. The case inspired the name for Richard Ramirez's Texas experimental noise group Black Leather Jesus. In 2012, a short
opera piece composed by Patrik Jarlestam and Jonas Bernander was based on the kidnapping, and premiered in Stockholm, Sweden under the name of Den 4444: e dagen
(The 4444th day). Additionally, the main plot of The Poughkeepsie Tapes (2007) was based on this case. An updated version of Stan's story, Colleen Stan, The
Simple Gifts of Life by Jim Green, was published in 2009. On September 10, 2016, a television movie based on the case titled Girl in the Box premiered on
Lifetime Network; the movie was followed by a two - hour documentary called Colleen Stan: Girl in the Box.
</item 10>

<item 11>
Mount Meigs Campus
The Mount Meigs Campus is a juvenile corrections facility of the Alabama Department of Youth Services located in Mount Meigs, unincorporated Montgomery County;
the campus serves as the agency's administrative headquarters. The campus, which can house 264 boys, is next to Interstate 85 North and about east of Downtown
Montgomery. Since 2015, the separate J. Walter Wood Treatment facility for 24 girls is also located in the Mount Meigs Campus.
</item 11>

<item 12>
San Luis Bridge
The San Luis Bridge, also known as State Bridge or Bridge over Culebra Creek, is a historic open spandrel arch bridge that crosses Culebra Creek in San Luis,
Colorado. It was built in 1911 as a road bridge, but now serves pedestrian traffic. It is listed on the National Register of Historic Places.
</item 12>

<item 13>
Catherine Creek
Catherine Creek is a creek in northeastern Oregon, United States. A tributary of the Grande Ronde River, it is the second-longest stream in the Grande Ronde
Valley. Originating in the foothills of the Wallowa Mountains, it flows generally northwest through Catherine Creek State Park and the city of Union before
joining the river.
</item 13>

<item 14>
Capital punishment in the United States
At times when a death sentence is affirmed on direct review, it is considered final. Yet, supplemental methods to attack the judgment, though less familiar than
a typical appeal, do remain. These supplemental remedies are considered collateral review, that is, an avenue for upsetting judgments that have become otherwise
final. Where the prisoner received his death sentence in a state-level trial, as is usually the case, the first step in collateral review is state collateral
review. (If the case is a federal death penalty case, it proceeds immediately from direct review to federal habeas corpus.) Although all states have some type
of collateral review, the process varies widely from state to state. Generally, the purpose of these collateral proceedings is to permit the prisoner to
challenge his sentence on grounds that could not have been raised reasonably at trial or on direct review. Most often these are claims, such as ineffective
assistance of counsel, which requires the court to consider new evidence outside the original trial record, something courts may not do in an ordinary appeal.
State collateral review, though an important step in that it helps define the scope of subsequent review through federal habeas corpus, is rarely successful in
and of itself.
</item 14>

<item 15>
Capital punishment in the United States
Other capital crimes include: the use of a weapon of mass destruction resulting in death, espionage, terrorism, certain violations of the Geneva Conventions
that result in the death of one or more persons, and treason at the federal level; aggravated rape in Louisiana, Florida, and Oklahoma; extortionate kidnapping
in Oklahoma; aggravated kidnapping in Georgia, Idaho, Kentucky and South Carolina; aircraft hijacking in Alabama and Mississippi; assault by an escaping capital
felon in Colorado; armed robbery in Georgia; drug trafficking resulting in a person's death in Florida; train wrecking which leads to a person's death, and
perjury which leads to a person's death in California, Colorado, Idaho and Nebraska.
</item 15>

<item 16>
Civil Rights Congress
The Civil Rights Congress (CRC) was a United States civil rights organization, formed in 1946 at a national conference for radicals and disbanded in 1956. It
succeeded the International Labor Defense, the National Federation for Constitutional Liberties, and the National Negro Congress, serving as a defense
organization. Beginning about 1948, it became involved in representing African Americans sentenced to death and other highly prominent cases, in part to
highlight racial injustice in the United States. After Rosa Lee Ingram and her two teenage sons were sentenced in Georgia, the CRC conducted a national appeals
campaign on their behalf, their first for African Americans.
</item 16>

<item 17>
Devils Fork State Park
Devils Fork State Park is in northwestern South Carolina on the eastern edge of the Sumter National Forest at the edge of 7,500-acre (3,035 ha) Lake Jocassee.
It is located three miles (5 km) off SC 11, the Cherokee Scenic Highway, near the town of Salem, South Carolina.
</item 17>

<item 18>
Capital punishment in the United States
The death penalty is sought and applied more often in some jurisdictions, not only between states but within states. A 2004 Cornell University study showed that
while 2.5 percent of murderers convicted nationwide were sentenced to the death penalty, in Nevada 6 percent were given the death penalty. Texas gave 2 percent
of murderers a death sentence, less than the national average. Texas, however, executed 40 percent of those sentenced, which was about four times higher than
the national average. California had executed only 1 percent of those sentenced.
</item 18>

<item 19>
Warren, Kentucky
Warren is an unincorporated community and coal town in Knox County, Kentucky, United States. It was also known as Cumberland Station.
</item 19>

<item 20>
Scott Cooley
Scott Cooley (1845 – June 1876) was an Old West Texas Ranger and later outlaw, best known for his association with gunman Johnny Ringo.
</item 20>

<item 21>
Clement Claiborne Clay
Clement Claiborne Clay (December 13, 1816 – January 3, 1882), also known as C. C. Clay, Jr., was a United States Senator (Democrat) from the state of Alabama
from 1853 to 1861, and a Confederate States Senator from Alabama from 1862 to 1864. His portrait appeared on the Confederate one-dollar note (4th issue and
later).
</item 21>

<item 22>
National Center for State Courts
The National Center for State Courts (NCSC) is a non-profit organization charged with improving judicial administration in the United States and around the
world. It functions as a think-tank, library, non-profit consulting firm for the courts, advocate for judicial and legislative reform, and a center of education
in the field of judicial administration.
</item 22>

<item 23>
Reynolds v. United States
Reynolds v. United States, 98 U.S. 145 (1878), was a Supreme Court of the United States case that held that religious duty was not a defense to a criminal
indictment. "Reynolds" was the first Supreme Court opinion to address the First Amendment's protection of religious liberties, impartial juries and the
Confrontation Clauses of the Sixth Amendment.
</item 23>

<item 24>
Calamus, Wisconsin
Calamus is a town in Dodge County, Wisconsin, United States. The population was 1,005 at the 2000 census. The unincorporated community of South Beaver Dam is
located in the town. The unincorporated community of Lost Lake is also located partially in the town.
</item 24>

<item 25>
The Code of Conduct and the Vietnam Prisoners of War
The Code of Conduct and the Vietnam War is a report from an individual research project conducted by John McCain, Commander, United States Navy, at the National
War College. It has a 44 pages and was released on April 8, 1974.
</item 25>

<item 26>
Richland County, South Carolina
As of the 2010 United States Census, there were 384,504 people, 145,194 households, and 89,357 families residing in the county. The population density was 507.9
inhabitants per square mile (196.1/km2). There were 161,725 housing units at an average density of 213.6 per square mile (82.5/km2). The racial makeup of the
county was 47.3% white, 45.9% black or African American, 2.2% Asian, 0.3% American Indian, 0.1% Pacific islander, 1.9% from other races, and 2.2% from two or
more races. Those of Hispanic or Latino origin made up 4.8% of the population.
</item 26>

<item 27>
School corporal punishment
In state - run schools, and in private schools where at least part of the funding came from government, corporal punishment was outlawed by the British
Parliament in 1986, following a 1982 ruling by the European Court of Human Rights that such punishment could not be administered without parental consent, and
that a child's ``right to education ''could not be infringed by suspending children who, with parental approval, refused to submit to corporal punishment. In
other private schools, it was banned in 1998 (England and Wales), 2000 (Scotland) and 2003 (Northern Ireland). Schools had to keep a record of punishments
inflicted, and there are occasional press reports of examples of these`` punishment books'' having survived.
</item 27>

<item 28>
Capital punishment in the United States
Other states with long histories of no death penalty include Wisconsin (the only state with only one execution), Rhode Island (although later reintroduced, it
was unused and abolished again), Maine, North Dakota, Minnesota, West Virginia, Iowa, and Vermont. The District of Columbia has also abolished the death
penalty; it was last used in 1957. Oregon abolished the death penalty through an overwhelming majority in a 1964 public referendum but reinstated it in a 1984
joint death penalty/life imprisonment referendum by an even higher margin after a similar 1978 referendum succeeded but was not implemented due to judicial
rulings.
</item 28>

<item 29>
Capital punishment in the United States
Several states have never had capital punishment, the first being Michigan, which abolished it shortly after entering the Union. (However, the United States
government executed Tony Chebatoris at the Federal Correctional Institution in Milan, Michigan in 1938.) Article 4, Section 46 of Michigan's fourth Constitution
(ratified in 1963; effective in 1964) prohibits any law providing for the penalty of death. Attempts to change the provision have failed. In 2004, a
constitutional amendment proposed to allow capital punishment in some circumstances failed to make it on the November ballot after a resolution failed in the
legislature and a public initiative failed to gather enough signatures.
</item 29>

<item 30>
Capital punishment in the United States
Only around 6 percent of death sentences are overturned on state collateral review. In 2010, the death sentences of 53 inmates were overturned as a result of
legal appeals or high court reversals.
</item 30>

<item 31>
Capital punishment in the United States
As of November 2008, there is only one person on death row facing capital punishment who has not been convicted of murder. Demarcus Sears remains under a death
sentence in Georgia for the crime of "kidnapping with bodily injury." Sears was convicted in 1986 for the kidnapping and bodily injury of victim Gloria Ann
Wilbur. Wilbur was kidnapped and beaten in Georgia, raped in Tennessee, and murdered in Kentucky. Sears was never charged with the murder of Wilbur in Kentucky,
but was sentenced to death by a jury in Georgia for "kidnapping with bodily injury."
</item 31>

<item 32>
Coles Creek (Pennsylvania)
Coles Creek (also known as Cole's Creek) is a tributary of Fishing Creek, in Columbia County, Pennsylvania and Sullivan County, Pennsylvania, in the United
States. It is long and is the first named tributary of Fishing Creek downstream of where East Branch Fishing Creek and West Branch Fishing Creek meet to form
Fishing Creek. The creek is on the edge of Columbia County and parts of its watershed are in Luzerne County.
</item 32>

<item 33>
Central Prison
Central Prison is a prison operated by the North Carolina Department of Correction (NCDOC) in Raleigh, North Carolina. The prison, west of Downtown Raleigh, is
on of land and is bounded by a double wire fence with a razor ribbon on top. NCDOC describes the original building as "castle-like."
</item 33>

<item 34>
Capital punishment in the United States
Capital punishment is a legal penalty in the United States, currently used by 31 states and the federal government. Its existence can be traced to the beginning
of the American colonies. The United States is the only Western country currently applying the death penalty, one of 57 countries worldwide applying it, and was
the first to develop lethal injection as a method of execution, which has since been adopted by five other countries.
</item 34>

<item 35>
Raven Creek
Raven Creek is a tributary of Fishing Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Sugarloaf
Township, Benton Township, and Fishing Creek Township. The watershed of the creek has an area of . Numerous bridges, both covered and non-covered, have been
built over the creek. Its main tributary is East Branch Raven Creek.
</item 35>

<item 36>
Cold Brook Dam
Cold Brook Dam is a dam in Fall River County, South Dakota in the southwestern part of the state, south of the Black Hills.
</item 36>

<item 37>
Capital punishment in the United States
Puerto Rico's constitution expressly forbids capital punishment, stating "The death penalty shall not exist", setting it apart from all U.S. states and
territories other than Michigan, which also has a constitutional prohibition (eleven other states and the District of Columbia have abolished capital punishment
through statutory law). However, capital punishment is still applicable to offenses committed in Puerto Rico, if they fall under the jurisdiction of the federal
government, though federal death penalty prosecutions there have generated significant controversy.
</item 37>

<item 38>
Roaring Creek, North Carolina
Roaring Creek is an unincorporated community in Avery County, North Carolina, United States. The community was named after Roaring Creek, which flows in the
area. The community is located along US 19-E, between the communities of Frank and Plumtree.
</item 38>

<item 39>
Modern display of the Confederate battle flag
The Confederate battle flag was raised over the State House on April 11, 1961 at the request of Representative John May, ostensibly as a part of opening
celebrations of the Confederate War Centennial, according to Dr. Daniel Hollis, an appointed member of the centennial commission. Many historians point out that
the appearance of the flag likely had a more nefarious purpose: to symbolize Southern defiance in the face of a burgeoning Civil Rights Movement. In March 1962,
lawmakers passed a resolution directing the flag be flown over the State House. As Time magazine later noted, the move was ``a states' - rights rebuff to
desegregation. ''
</item 39>

<item 40>
Washington State Prison
Washington State Prison is located in Davisboro in Washington County, Georgia. It is a facility for a maximum of 1548 adult male inmates at minimum and medium
security. It is a part of the Georgia Department of Corrections.
</item 40>

<item 41>
Capital punishment in Ireland
Capital punishment in the Republic of Ireland was abolished in statute law in 1990, having been abolished in 1964 for most offences including ordinary murder.
The last to be executed was Michael Manning, hanged for murder in 1954. All subsequent death sentences, the last handed down in 1985, were commuted by the
President, on the advice of the Government, to terms of imprisonment of up to 40 years. The Twenty - first Amendment of the constitution, passed by referendum
in 2001, prohibits the reintroduction of the death penalty, even during a state of emergency or war. Capital punishment is also forbidden by several human
rights treaties to which the state is a party.
</item 41>

<item 42>
Daniel Dunklin
Daniel Dunklin (January 14, 1790 – August 25, 1844) was the fifth Governor of Missouri, serving from 1832 to 1836. He also served as the state's third
Lieutenant Governor. Dunklin is considered the "Father of Public Schools" in Missouri. Dunklin was also the father-in-law of Missouri Lieutenant Governor
Franklin Cannon. Dunklin County, in the Missouri bootheel, is named so in his honor.
</item 42>

<item 43>
Capital punishment in Illinois
Democratic Governor Pat Quinn signed legislation on March 9, 2011 to abolish the death penalty in Illinois to go into effect July 1, 2011, and commuted the
death sentences of the fifteen inmates on Illinois' death row to life imprisonment. Quinn was criticized for signing the bill after saying that he supported the
death penalty during the 2010 gubernatorial campaign after which he defeated the Republican candidate with 50.4% of the vote.
</item 43>

<item 44>
Congaree National Park
Congaree National Park is a American national park in central South Carolina. The park received its official designation in 2003 as the culmination of a
grassroots campaign that began in 1969. The park preserves the largest tract of old growth bottomland hardwood forest left in the United States. The lush trees
growing in its floodplain forest are some of the tallest in the eastern United States, forming one of the highest temperate deciduous forest canopies remaining
in the world. The Congaree River flows through the park. About are designated as a wilderness area.
</item 44>

<item 45>
Felix Ives Batson
Born in Dickson County, Tennessee, he later moved to Clarksville, Arkansas and established a law practice. He was admitted to the bar in 1841 and was one of the
first attorneys in Johnson County. From 1853 to 1858 he was a circuit judge for the Fourth Judicial Circuit of Arkansas. In 1858 he served as a justice of the
Arkansas Supreme Court, a position he resigned in 1860. Batson as a delegate to Arkansas Secession Convention prior to the Civil War in 1861 and voted for
secession. During the American Civil War, he represented the First Congressional District of northwest Arkansas in the First Confederate Congress and the Second
Confederate Congress House of Representatives. Batson defeated well known Arkansas politician Hugh French Thomason to win election in November 1861.
</item 45>

<item 46>
Hanged, drawn and quartered
Although the Act of Parliament defining high treason remains on the United Kingdom's statute books, during a long period of 19th - century legal reform the
sentence of hanging, drawing, and quartering was changed to drawing, hanging until dead, and posthumous beheading and quartering, before being abolished in
England in 1870. The death penalty for treason was abolished in 1998.
</item 46>

<item 47>
Fremont Correctional Facility
Fremont Correctional Facility (FCF) is a state prison located in the East Canon prison complex in Fremont County, just east of Canon City, Colorado.
</item 47>

<item 48>
Abolition of Corporal Punishment Act, 1997
The Abolition of Corporal Punishment Act, 1997 (Act No. 33 of 1997) is an act of the Parliament of South Africa that abolished judicial corporal punishment. It
followed the Constitutional Court's 1995 decision in the case of S v Williams and Others that caning of juveniles was unconstitutional. Although the ruling in S
v Williams was limited to the corporal punishment of males under the age of 21, Justice Langa mentioned in dicta that there was a consensus that corporal
punishment of adults was also unconstitutional.
</item 48>

<item 49>
Capital punishment in the United States
In New Jersey and Illinois, all death row inmates had their sentences commuted to life in prison without parole when the death penalty repeal bills were signed
into law. In Maryland, Governor Martin O'Malley commuted the state's four remaining death sentences to life in prison without parole in January 2015. While the
bill repealing capital punishment in Connecticut was not retroactive, the Connecticut Supreme Court ruled in 2015 in State v. Santiago that the legislature's
decision to prospectively abolish capital punishment rendered it an offense to "evolving standards of decency," thus commuting the sentences of the 11 men
remaining on death row to life in prison without parole. New Mexico may yet execute two condemned inmates sentenced prior to abolition, and Nebraska has ten
death row inmates who may still be executed despite abolition.
</item 49>

<item 50>
Death in the West
Death in the West is a 1976 documentary film directed by Martin Smith, which is believed to contain the first recorded admission from a tobacco company
representative that smoking causes health problems.
</item 50>

<item 51>
Guillotine
Laquiante, an officer of the Strasbourg criminal court, designed a beheading machine and employed Tobias Schmidt, a German engineer and harpsichord maker, to
construct a prototype. Antoine Louis is also credited with the design of the prototype. The memoirs of the official executioner claim that King Louis XVI (an
amateur locksmith) recommended that an oblique blade be used instead of a crescent blade, lest the blade not fit all necks (ironically, the king's own was
offered up discreetly as an example). The first execution by guillotine was performed on highwayman Nicolas Jacques Pelletier on 25 April 1792. He was executed
in front of what is now the city hall of Paris (Place de l'hôtel de ville). All citizens deemed guilty of a crime punishable by death were from then on executed
there, until the scaffold was moved on 21 August to the Place du Carrousel.
</item 51>

<item 52>
William Cooper Nell
William Cooper Nell (December 16, 1816 – May 25, 1874) was an African-American abolitionist, journalist, publisher, author, and civil servant of Boston,
Massachusetts, who worked for integration of schools and public facilities in the state. Writing for abolitionist newspapers "The Liberator" and "The North
Star", he helped publicize the anti-slavery cause. He published the "North Star" from 1847 to 18xx, moving temporarily to Rochester, New York.
</item 52>

<item 53>
Defot Creek
Defot Creek is a creek located in the Stikine Region of British Columbia. The creek is a tributary of the west fork of the Canyon River. Defot Creek is located
north west of Dease Lake. The creek came to prominence when John Defot discovered gold there in 1878. Two hundred miners moved into the region and created a
camp called Defot. Defot was mined using wing damming and sluicing. By 1880 fewer than 40 miners remained at the creek as the gold supply dwindled.
</item 53>

<item 54>
Capital punishment in the United States
Within the context of the overall murder rate, the death penalty cannot be said to be widely or routinely used in the United States; in recent years the average
has been about one execution for about every 700 murders committed, or 1 execution for about every 325 murder convictions. However, 32 of the 50 states still
execute people. Among them, Alabama has the highest per capita rate of death sentences. This is due to judges overriding life imprisonment sentences and
imposing the death penalty. No other states allow this.
</item 54>

<item 55>
A River Runs Through It (film)
Soon after the fishing excursion, Norman is again contacted by the police. They tell him that Paul has been found beaten to death in an alley, and that all the
bones in his right hand have also been broken. Norman goes home and tells his parents the sad news. The story then jumps ahead a few years to a sermon being
given by John with Mrs. Maclean, Norman, Jessie and their two children in attendance. The narrator mentions that John dies soon after this sermon. The last
scene is of Norman as an old man, back in the Montana river where he used to fish with his family many years before. He mentions that nearly everyone from his
youth is dead, including Jessie, and that he is haunted by waters.
</item 55>

<item 56>
Nickelsville, Virginia
Nickelsville is a town in Scott County, Virginia, United States. The population was 383 at the 2010 census. It is part of the Kingsport–Bristol (TN)–Bristol
(VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the
"Tri-Cities" region.
</item 56>

<item 57>
Oscar Branch Colquitt
Oscar Branch Colquitt (December 16, 1861 – March 8, 1940) was the 25th Governor of Texas from January 17, 1911 to January 19, 1915. He was a member of the
Democratic Party. Gov. Colquitt defended the actions of the Texas Rangers who allegedly crossed into Mexico in pursuit of the body of Clemente Vergara in March
1914.
</item 57>

<item 58>
WGCK-FM
WGCK-FM is a Contemporary Christian-formatted broadcast radio station licensed to Coeburn, Virginia, serving Dickenson and Wise counties in Virginia and Letcher
County in Kentucky. WGCK-FM is owned and operated by Letcher County Broadcasting, Inc.
</item 58>

<item 59>
Colt Python
In October 1999, Colt Manufacturing Co. announced that it was ceasing production of Python revolvers. In a 2000 follow - up letter to distributors, the company
cited changing market conditions and the costs of defending lawsuits as the reasons for the discontinuation of the Python line, as well as a number of other
models. The Colt Custom Gun Shop continued making a limited number of Pythons on special order until 2005, when even this limited production ceased.
</item 59>

<item 60>
True Grit (1969 film)
Frank Ross (John Pickard) is murdered by his hired hand, Tom Chaney (Jeff Corey). Ross's young daughter, Mattie (Kim Darby), travels to Fort Smith, Arkansas,
where she hires aging U.S. Marshal Reuben ``Rooster ''J. Cogburn (John Wayne) to bring Chaney in, raising his fee by shrewdly horse trading with Colonel
Stonehill (Strother Martin). Mattie has heard that Cogburn has`` true grit.'' She gives him a payment to track and capture Chaney, who has taken up with outlaw
``Lucky ''Ned Pepper (Robert Duvall) in Indian Territory (modern - day Oklahoma).
</item 60>

<item 61>
Capital punishment in the United States
Congress acted defiantly toward the Supreme Court by passing the Drug Kingpin Act of 1988 and the Federal Death Penalty Act of 1994 that made roughly fifty
crimes punishable by death, including crimes that do not always involve the death of someone. Such non-death capital offenses include treason, espionage (spying
for another country), and high-level drug trafficking. Since no one has yet been sentenced to death for such non-death capital offenses, the Supreme Court has
not ruled on their constitutionality.
</item 61>

<item 62>
Quail, Texas
Quail is a rural small town and census-designated place in Collingsworth County, Texas, United States. The population was 19 at the 2010 census, down from 33 at
the 2000 census. The town has a post office, a general store, a small hotel and an income tax service.
</item 62>

<item 63>
Richland County, South Carolina
The per capita income for the county was $25,805. About 10.0% of families and 14.5% of the population were below the poverty line, including 17.6% of those
under age 18 and 9.7% of those age 65 or over.
</item 63>

<item 64>
Briar Creek (Susquehanna River tributary)
Briar Creek is a tributary of the Susquehanna River in Columbia County, Pennsylvania, in the United States. It is in length. The stream has a watershed area of
33.0 square miles. It flows through Briar Creek Township and the borough of Briar Creek. The area near the creek was originally inhabited by the Lenni Lenape
and the Shawanese. European settlers arrived in the 1770s.
</item 64>

<item 65>
Ronald Ryan
Ronald Joseph Ryan (21 February 1925 -- 3 February 1967) was the last person to be legally executed in Australia. Ryan was found guilty of shooting and killing
warder George Hodson during an escape from Pentridge Prison, Victoria, in 1965. Ryan's hanging was met with some of the largest public protests in the history
of Australia and led to the end of capital punishment. The death penalty was abolished in 1985.
</item 65>

<item 66>
Multiracial Americans
Racial discrimination continued to be enacted in new laws in the 20th century, for instance the one-drop rule was enacted in Virginia's 1924 Racial Integrity
Law and in other southern states, in part influenced by the popularity of eugenics and ideas of racial purity. People buried fading memories that many whites
had multiracial ancestry. Many families were multiracial. Similar laws had been proposed but not passed in the late nineteenth century in South Carolina and
Virginia, for instance. After regaining political power in Southern states by disenfranchising blacks, white Democrats passed laws to impose Jim Crow and racial
segregation to restore white supremacy. They maintained these until forced to change in the 1960s and after by enforcement of federal legislation authorizing
oversight of practices to protect the constitutional rights of African Americans and other minority citizens.
</item 66>

<item 67>
Heresy
Within six years of the official criminalization of heresy by the Emperor, the first Christian heretic to be executed, Priscillian, was condemned in 386 by
Roman secular officials for sorcery, and put to death with four or five followers. However, his accusers were excommunicated both by Ambrose of Milan and Pope
Siricius, who opposed Priscillian's heresy, but "believed capital punishment to be inappropriate at best and usually unequivocally evil". For some years after
the Reformation, Protestant churches were also known to execute those they considered heretics, including Catholics. The last known heretic executed by sentence
of the Roman Catholic Church was Spanish schoolmaster Cayetano Ripoll in 1826. The number of people executed as heretics under the authority of the various
"ecclesiastical authorities"[note 1] is not known.[note 2] One of the first examples of the word as translated from the Nag Hammadi's Apocalypse of Peter was"
they will cleave to the name of a dead man thinking that they will become pure.
</item 67>

<item 68>
Age of consent reform
In June 2005, a bill was proposed before the General Assembly of Georgia (USA) to raise the age of consent from 16 to 18. The bill failed, however. The Georgia
age of consent was 14 from the Progressive era until 1995, when a bill proposed by state Senator Steve Langford to make 16 the age of consent passed. In 2006,
following the infamous case of Genarlow Wilson (Wilson v. State), aggravated child molestation was reduced to a misdemeanor with a maximum of one year in prison
if the offender was under 19, the victim was either 14 or 15 years old, and the offender is no more than 48 months older than the victim. (Georgia penal code,
16 - 6 - 4). Previously aggravated child molestation (at any age) carried 10 -- 20 years imprisonment regardless of the age difference between the victim and
offender.
</item 68>

<item 69>
Capital punishment in New Zealand
Capital punishment in New Zealand first appeared in a codified form when it became a British territory in 1840, and was first employed in 1842. It was last used
in 1957, abolished for murder in 1961, and abolished altogether, including for treason, in 1989. During the period that it was in effect, 85 people were
executed.
</item 69>

<item 70>
Kangaroo court
The term kangaroo court is often erroneously believed to have its origin from Australia's courts while it was a penal colony. However, the first published
instance of the term is from an American source in the year 1853. Some sources suggest that it may have been popularized during the California Gold Rush of
1849, along with mustang court, as a description of the hastily carried - out proceedings used to deal with the issue of claim jumping miners. Ostensibly the
term comes from the notion of justice proceeding ``by leaps '', like a kangaroo -- in other words,`` jumping over'' (intentionally ignoring) evidence that would
be in favour of the defendant. Another possibility is that the phrase could refer to the pouch of a kangaroo, meaning the court is in someone's pocket. The
phrase is popular in the UK, US, Australia and New Zealand and is still in common use.
</item 70>

<item 71>
United States v. Seale
United States v. Seale is a federal criminal case in the United States, in which Ku Klux Klan member James Ford Seale was prosecuted and convicted for his role
in the racially motivated murders in 1964 of two black teens.
</item 71>

<item 72>
Justice, West Virginia
Justice is a census-designated place in Mingo County, West Virginia, United States. Justice is located on U.S. Route 52 southeast of Gilbert. Justice has a post
office with ZIP code 24851. As of the 2010 census, its population was 412.
</item 72>

<item 73>
Coxs Creek (Belfield, New South Wales)
Coxs Creek, a watercourse of the Cooks River catchment, is located in the Inner West of Sydney, in New South Wales, Australia.
</item 73>

<item 74>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 74>

<item 75>
Death Unexplained
Death Unexplained is a British documentary series about the investigation of deaths in West London. It was shown on BBC One in February 2012 and follows coroner
Alison Thompson, pathologists and other staff who deal with over 4,000 cases per year. The team works in co-operation with her to determine the cause of
initially unexplained deaths which occur in her jurisdiction. Each episode is 40 minutes long.
</item 75>

<item 76>
County Line Bowstring
The County Line Bowstring is a bridge located near unincorporated Hollis, Kansas, United States, that is listed on the National Register of Historic Places. It
spans West Creek on the border between Cloud and Republic counties and has a wooden deck with a bowstring pony truss.
</item 76>

<item 77>
McCauley Mountain (Pennsylvania)
McCauley Mountain (also known as McAuley Mountain or McCauley's Mountain) is a mountain in Columbia County, Pennsylvania, in the United States. Its official
elevation is above sea level. The mountain is a synclinal mountain. Main rock formations on and near it include the Mauch Chunk Formation and the Pottsville
Formation. There are also coal deposits on it. The coal deposits were discovered in 1826 and mining of them began in the 1850s. However, coal mining on the east
side of the mountain proved to be a commercial failure. There are a number of ponds on the mountain, some of which were created during the mining. However,
others are natural vernal pools. Some of the ponds are surrounded by hemlocks and deciduous trees. Major streams near the mountain include Scotch Run, Beaver
Run, and Catawissa Creek. The mountain is named after Alexander McCauley, who settled there in 1774.
</item 77>

<item 78>
Trial of Daniel Dean
The Daniel Dean Trial of Scott County, Virginia was a trial that took place in the town of Estiville (Gate City), Virginia in July 1877. What makes this trial
unique is that it was the first and only time that an individual was convicted of murder in the state of Virginia based solely on circumstantial evidence.
</item 78>

<item 79>
Capital punishment in the United States
The method of execution of federal prisoners for offenses under the Violent Crime Control and Law Enforcement Act of 1994 is that of the state in which the
conviction took place. If the state has no death penalty, the judge must choose a state with the death penalty for carrying out the execution. For offenses
under the Drug Kingpin Act of 1988, the method of execution is lethal injection. The Federal Correctional Complex in Terre Haute, Indiana is currently the home
of the only death chamber for federal death penalty recipients in the United States, where inmates are put to death by lethal injection. The complex has so far
been the only location used for federal executions post-Gregg. Timothy McVeigh and Juan Garza were put to death in June 2001, and Louis Jones, Jr. was put to
death on March 18, 2003.
</item 79>

<item 80>
Warren Hill (murderer)
Warren Hill (June 1960 – January 27, 2015) was a prisoner executed in Georgia in the United States. Hill was originally sentenced to life imprisonment for
shooting and killing his girlfriend, Myra Wright, in 1985. He was subsequently sentenced to death for killing his cellmate, Joseph Handspike. In 1990 Hill
killed Handspike in their cell by bludgeoning him to death with a wooden board studded with nails.
</item 80>

<item 81>
Cao (state)
Later on, the States of Cao and Song became hostile towards each other. Duke Jing of Song captured Duke Dao of Cao in 515 BC and held him prisoner until his
death. Thereafter, disorder broke out in Cao and Duke Dao's successors Duke Sheng of Cao and Duke Yin of Cao were killed one after another. Duke Fei of Cao
became ruler and betrayed the State of Jin by invading the State of Song. As a result, Duke Jing of Song attacked Cao. No troops from the State of Jin came to
the rescue such that the State of Cao was exterminated in 487 BC after the capture of Duke Fei of Cao.
</item 81>

<item 82>
Old Sparky
It was the sole means of execution in Florida from 1924 until 2000, when the Florida State Legislature, under pressure from the U.S. Supreme Court, signed
lethal injection into law. Although no one has been executed in this manner since 1999, prisoners awaiting execution on Florida's death row may still be
electrocuted at their request. It is currently located in Florida State Prison on the outskirts of Starke. It was notorious for frequent malfunctions in the
1990s, namely in the cases of Jesse Tafero (executed May 4, 1990), Pedro Medina (executed March 25, 1997) and Allen Lee Davis (executed July 8, 1999).
Reportedly, six - inch flames shot out of Tafero's head and 12 - inch flames shot out of Medina's head, raising the question whether use of the electric chair
was cruel and unusual punishment. After the Medina execution, Florida Attorney General Bob Butterworth commented, ``People who wish to commit murder, they'd
better not do it in the state of Florida because we may have a problem with the electric chair. ''
</item 82>

<item 83>
Capital punishment in California
On July 16, 2014, federal judge Cormac J. Carney of the United States District Court ruled that California's death penalty system is unconstitutional because it
is arbitrary and plagued with delay. The state has not executed a prisoner since 2006. The judge stated that the current system violates the Eighth Amendment's
ban on cruel and unusual punishment by imposing a sentence that ``no rational jury or legislature could ever impose: life in prison, with the remote possibility
of death. ''
</item 83>

<item 84>
Tennessee
Capital punishment has existed in Tennessee at various times since statehood. Before 1913 the method of execution was hanging. From 1913 to 1915 there was a
hiatus on executions but they were reinstated in 1916 when electrocution became the new method. From 1972 to 1978, after the Supreme Court ruled (Furman v.
Georgia) capital punishment unconstitutional, there were no further executions. Capital punishment was restarted in 1978, although those prisoners awaiting
execution between 1960 and 1978 had their sentences mostly commuted to life in prison. From 1916 to 1960 the state executed 125 inmates. For a variety of
reasons there were no further executions until 2000. Since 2000, Tennessee has executed six prisoners and has 73 prisoners on death row (as of April 2015).
</item 84>

<item 85>
Devil's Courthouse
Devil's Courthouse is a mountain in the Appalachian Mountains of western North Carolina in the United States of America. The mountain is located at the Western
edge of the Pisgah National Forest about 10 miles (16 kilometers) northwest of Brevard and 28 miles (45 kilometers) southwest of Asheville. Located at milepost
422.4 (kilometer 679.8 km) of the Blue Ridge Parkway, the Devil's Courthouse has a moderate/strenuous trail climbing a half mile to its peak where panoramic
views can be seen.
</item 85>

<item 86>
Blue Chip Conference
The Blue Chip Conference is a high school athletic conference in southwestern Indiana, United States. The conference's members are small A or AA high schools
located in Daviess, Dubois, Gibson, Knox, and Martin counties. The BCC was founded in 1968, with Barr-Reeve, Bloomfield, Loogootee, North Daviess, North Knox,
South Knox, and Springs Valley. Barr-Reeve had to wait until 1969 to be released from the Patoka Valley Conference to play in the league, and Loogootee also had
to wait until 1970 to leave the Southwestern Indiana Conference. The conference grew to 11 schools in the mid-1970s, but for the most part has stabilized at
nine schools since then with the only exception being the 6 year period between the addition of Wood Memorial in 2000 and loss of Forest Park in 2006 where the
count was at 10.
</item 86>

<item 87>
Rooster Cogburn (film)
Rooster Cogburn is a 1975 American Western adventure film directed by Stuart Millar and starring John Wayne (in his penultimate film), reprising his role as
U.S. Marshal Reuben J. "Rooster" Cogburn, and Katharine Hepburn. Written by Martha Hyer, based on the character Rooster Cogburn created by Charles McColl Portis
in his 1968 western novel "True Grit", the film is about an aging one-eyed lawman whose badge was recently suspended for a string of routine arrests that ended
in bloodshed. To earn back his badge, he is tasked with bringing down a ring of bank robbers that has hijacked a wagon shipment of nitroglycerin. He is helped
by a spinster searching for her father's killer. "Rooster Cogburn" is a sequel to the 1969 film "True Grit".
</item 87>

<item 88>
Broward Correctional Institution
The Broward Correctional Institution (BCI) was a correctional facility located in the former Country Estates CDP and in Southwest Ranches, Florida, operated by
the Florida Department of Corrections. The Region IV Correctional Facility Office is located on the grounds of Broward Correctional Institution in the former
Country Estates CDP. The prison was in proximity to Pembroke Pines. It was located along Sheridan Street, near U.S. Route 27.
</item 88>

<item 89>
King Kobra III
King Kobra III, released in 1988 on New Renaissance Records, was the first and last album by the Edwards, Michael-Phillips, Northrup, Hart and Appice line-up of
King Kobra. After the demise of the original line-up, remaining members Carmine Appice and David Michael-Phillips teamed up with Johnny Edwards, Jeff Northrup
and Larry Hart, all 3 members of the Sacramento, CA band Northrup at the time.
</item 89>

<item 90>
Cedar Creek (Dix River tributary)
Cedar Creek, located in Lincoln County in south-central Kentucky, USA, is an tributary to the Dix River. Via the Dix, Kentucky and Ohio rivers, it is part of
the Mississippi River watershed. In 2002, a section of Cedar Creek was impounded to form Cedar Creek Lake.
</item 90>

<item 91>
Arcadia, Tennessee
Arcadia is an unincorporated community located in Sullivan County, Tennessee, just outside Kingsport's eastern city limits. Arcadia, originally known as the
Reedy Creek Settlement, was one of the earliest settlements in present-day Tennessee. Daniel Boone's Wilderness Road ran through this community in 1775. Arcadia
is listed in the National Register of Historical Places which includes the Thomas Fain Plantation. Thomas Fain named his plantation "Arcadia" to which the
surrounding community became known. Arcadia is part of the Kingsport–Bristol (TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the
Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the Tri-Cities region.
</item 91>

<item 92>
Capital punishment in the United States
Previous post-Furman mass clemencies took place in 1986 in New Mexico, when Governor Toney Anaya commuted all death sentences because of his personal opposition
to the death penalty. In 1991, outgoing Ohio Governor Dick Celeste commuted the sentences of eight prisoners, among them all four women on the state's death
row. And during his two terms (1979–1987) as Florida's Governor, Bob Graham, although a strong death penalty supporter who had overseen the first post-Furman
involuntary execution as well as 15 others, agreed to commute the sentences of six people on the grounds of "possible innocence" or "disproportionality."
</item 92>

<item 93>
Coles Bashford
Coles Bashford (January 24, 1816 – April 25, 1878) was an American lawyer and politician who became the fifth Governor of Wisconsin, and one of the founders of
the U.S. Republican Party. His one term as governor ended in a bribery scandal that ended in him fleeing Wisconsin, but he was later instrumental in the
government of the newly formed Arizona Territory.
</item 93>

<item 94>
Furman v. Georgia
In the following four years, 37 states enacted new death penalty laws aimed at overcoming the court's concerns about arbitrary imposition of the death penalty.
Several statutes that mandated bifurcated trials, with separate guilt - innocence and sentencing phases, and imposing standards to guide the discretion of
juries and judges in imposing capital sentences, were upheld in a series of Supreme Court decisions in 1976, led by Gregg v. Georgia. Other statutes enacted in
response to Furman, such as Louisiana's which mandated imposition of the death penalty upon conviction of a certain crime, were struck down in cases of that
same year.
</item 94>

<item 95>
Staunton, Illinois
Staunton is the second largest city in Macoupin County, Illinois, United States. As of the 2010 Census, the population was 5,139.
</item 95>

<item 96>
Thomas Trantino
Thomas Trantino (born February 11, 1938) is an American convicted murderer who was sentenced to life in prison for the execution style shooting deaths in 1963
of two police officers in Lodi, New Jersey. He was sentenced to death by electrocution, which was commuted to life in prison after the death penalty was
abolished in the 1970s. This began a long battle for parole, which continued until his release from prison in 2002.
</item 96>

<item 97>
Capital punishment in Oregon
In 1984, Measure 6 amended the state constitution to once more make the death penalty legal. Measure 7, a statutory measure passed in the same year, required a
separate sentencing hearing before a jury in cases of aggravated murder.
</item 97>

<item 98>
Eden Creek
The Eden Creek, a perennial stream of the Richmond River catchment, is located in Northern Rivers region in the state of New South Wales, Australia.
</item 98>

<item 99>
Poor People's Campaign
The SCLC announced the campaign on December 4, 1967. King delivered a speech which identified ``a kind of social insanity which could lead to national ruin.
''In January 1968, the SCLC created and distributed an`` Economic Fact Sheet'' with statistics explaining why the campaign was necessary. King avoided providing
specific details about the campaign and attempted to redirect media attention to the values at stake. The Poor People's Campaign held firm to the movement's
commitment to non-violence. ``We are custodians of the philosophy of non-violence, ''said King at a press conference.`` And it has worked''. King originally
wanted the Poor People's Campaign to start in Quitman County, Mississippi because of the intense and visible economic disparity there.
</item 99>

<item 100>
Edisto Beach State Park
Edisto Beach State Park is located on the coast of South Carolina, 50 miles south of Charleston, near the town of Edisto Beach in Colleton County.
</item 100>
=== END ITEM id=d75c7ddc7de07c1a ===

=== ITEM id=b271cc3627e6a6ef ===
Gold sentences and facts:
Sentence 0: Like other neighborhoods in New York City, the South Bronx has no official boundaries. The name has been used to represent poverty in the Bronx and applied to progressively more northern places so that by the 2000s Fordham Road was often used as a northern limit. The Bronx River more consistently forms an eastern boundary. The South Bronx has many high-density apartment buildings, low income public housing complexes, and multi-unit homes. The South Bronx is home to the Bronx County Courthouse, Borough Hall, and other government buildings, as well as Yankee Stadium. The Cross Bronx Expressway bisects it, east to west. The South Bronx has some of the poorest neighborhoods in the country, as well as very high crime areas.
  Fact 0.0: Like other neighborhoods in New York City, the South Bronx has no official boundaries.
  Fact 0.1: The name South Bronx has been used to represent poverty in the Bronx.
  Fact 0.2: The name South Bronx has been applied to progressively more northern places.
  Fact 0.3: By the 2000s Fordham Road was often used as a northern limit of the South Bronx.
  Fact 0.4: The Bronx River more consistently forms an eastern boundary of the South Bronx.
  Fact 0.5: The South Bronx has many high-density apartment buildings, low income public housing complexes, and multi-unit homes.
  Fact 0.6: The South Bronx is home to the Bronx County Courthouse, Borough Hall, and other government buildings.
  Fact 0.7: The South Bronx is home to Yankee Stadium.
  Fact 0.8: The Cross Bronx Expressway bisects the South Bronx, east to west.
  Fact 0.9: The South Bronx has some of the poorest neighborhoods in the country.
  Fact 0.10: The South Bronx has very high crime areas.
Sentence 1: Jorge Rafael Posada Villeta (born August 17, 1971) is a Puerto Rican former professional baseball catcher who played 17 seasons in Major League Baseball (MLB) for the New York Yankees. Posada produced strong offensive numbers for his position, recording a .273 batting average, 275 home runs, and 1,065 runs batted in (RBIs) during his career. A switch hitter, Posada was a five-time All-Star, won five Silver Slugger Awards, and was on the roster for four World Series championship teams.
  Fact 1.0: Jorge Rafael Posada Villeta was born on August 17, 1971.
  Fact 1.1: Jorge Posada is a Puerto Rican former professional baseball catcher.
  Fact 1.2: Posada played 17 seasons in Major League Baseball (MLB) for the New York Yankees.
  Fact 1.3: Posada recorded a .273 batting average during his career.
  Fact 1.4: Posada hit 275 home runs during his career.
  Fact 1.5: Posada had 1,065 runs batted in (RBIs) during his career.
  Fact 1.6: Posada was a switch hitter.
  Fact 1.7: Posada was a five-time All-Star.
  Fact 1.8: Posada won five Silver Slugger Awards.
  Fact 1.9: Posada was on the roster for four World Series championship teams.
Sentence 2: Before the official Opening Day against the Cleveland Indians on April 16, 2009, the Yankees hosted a two - game exhibition series at the stadium in early April against the Chicago Cubs. Grady Sizemore of the Indians was the first player to hit a grand slam off of Yankee pitcher Dámaso Marte. The Indians and 2008 Cy Young Award winner Cliff Lee spoiled the opening of the new stadium by winning 10 -- 2. Before the Yankees went to bat for the first time, the bat that Babe Ruth used to hit his first home run at the old Yankee Stadium in 1923 was placed momentarily on home plate. Jorge Posada hit the first Yankee home run in the new ballpark hitting his off Lee in the same game. Russell Branyan, while playing for the Seattle Mariners, was the first player to hit a home run off of the Mohegan Sun Restaurant in center field.
  Fact 2.0: Before the official Opening Day against the Cleveland Indians on April 16, 2009, the Yankees hosted a two-game exhibition series at the stadium in early April.
  Fact 2.1: The exhibition series was against the Chicago Cubs.
  Fact 2.2: Grady Sizemore of the Indians was the first player to hit a grand slam off Yankee pitcher Dámaso Marte.
  Fact 2.3: The Indians and 2008 Cy Young Award winner Cliff Lee spoiled the opening of the new stadium by winning 10-2.
  Fact 2.4: Before the Yankees went to bat for the first time, the bat that Babe Ruth used to hit his first home run at the old Yankee Stadium in 1923 was placed momentarily on home plate.
  Fact 2.5: Jorge Posada hit the first Yankee home run in the new ballpark.
  Fact 2.6: Posada hit that first Yankee home run off Lee in the same game.
  Fact 2.7: Russell Branyan, while playing for the Seattle Mariners, was the first player to hit a home run off the Mohegan Sun Restaurant in center field.

Retrieved items:
<item 1>
New York Yankees
The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball
(MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National
League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell
and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders
were officially renamed the Yankees in .
</item 1>

<item 2>
The Bronx
The Bronx is the home of the New York Yankees of Major League Baseball. The original Yankee Stadium opened in 1923 on 161st Street and River Avenue, a year that
saw the Yankees bring home their first of 27 World Series Championships. With the famous facade, the short right field porch and Monument Park, Yankee Stadium
has been home to many of baseball's greatest players including Babe Ruth, Lou Gehrig, Joe DiMaggio, Whitey Ford, Yogi Berra, Mickey Mantle, Reggie Jackson,
Derek Jeter and Mariano Rivera.
</item 2>

<item 3>
New York Yankees
The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball
(MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City, the other being the New York
Mets of the National League. In the 1901 season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank
Farrell and Bill Devery purchased the franchise (which had ceased operations) and moved it to New York City, renaming the club the New York Highlanders. The
Highlanders were officially renamed the Yankees in 1913.
</item 3>

<item 4>
Yankee Stadium
Before the official Opening Day against the Cleveland Indians on April 16, 2009, the Yankees hosted a two - game exhibition series at the stadium in early April
against the Chicago Cubs. Grady Sizemore of the Indians was the first player to hit a grand slam off of Yankee pitcher Dámaso Marte. The Indians and 2008 Cy
Young Award winner Cliff Lee spoiled the opening of the new stadium by winning 10 -- 2. Before the Yankees went to bat for the first time, the bat that Babe
Ruth used to hit his first home run at the old Yankee Stadium in 1923 was placed momentarily on home plate. Jorge Posada hit the first Yankee home run in the
new ballpark hitting his off Lee in the same game. Russell Branyan, while playing for the Seattle Mariners, was the first player to hit a home run off of the
Mohegan Sun Restaurant in center field.
</item 4>

<item 5>
Yankee Stadium
Yankee Stadium is a stadium located in the Concourse neighborhood of the Bronx in New York City. It serves as the home ballpark for the New York Yankees of
Major League Baseball (MLB), and is also the home park for New York City FC of Major League Soccer (MLS). The $2.3 billion stadium, built with $1.2 billion in
public subsidies, replaced the original Yankee Stadium in 2009. It is located one block north of the original, on the 24 - acre (9.7 ha) former site of Macombs
Dam Park; the 8 - acre (3.2 ha) site of the original stadium is now a public park called Heritage Field.
</item 5>

<item 6>
Derek Jeter
310 Hits 3,465 Home runs 260 Runs batted in 1,311 Teams New York Yankees (1995 -- 2014) Career highlights and awards 14 × All - Star (1998 -- 2002, 2004, 2006
-- 2012, 2014) 5 × World Series champion (1996, 1998 -- 2000, 2009) World Series MVP (2000) AL Rookie of the Year (1996) 5 × Gold Glove Award (2004 -- 2006,
2009 -- 2010) 5 × Silver Slugger Award (2006 -- 2009, 2012) 2 × AL Hank Aaron Award (2006, 2009) Roberto Clemente Award (2009) New York Yankees No. 2 retired
New York Yankees captain (2003 -- 2014)
</item 6>

<item 7>
South Bronx
The phrase ``The Bronx is burning, ''attributed to Howard Cosell during Game 2 of the 1977 World Series featuring the New York Yankees and Los Angeles Dodgers,
refers to the arson epidemic caused by the total economic collapse of the South Bronx during the 1970s. During the game, as ABC switched to a generic helicopter
shot of the exterior of Yankee Stadium, an uncontrolled fire could clearly be seen burning in the ravaged South Bronx surrounding the park, leading Cosell to
intone,`` There it is, ladies and gentlemen, the Bronx is burning.''
</item 7>

<item 8>
Jacoby Ellsbury
Jacoby Ellsbury Ellsbury with the Yankees in 2014 New York Yankees -- No. 22 Center fielder Born: (1983 - 09 - 11) September 11, 1983 (age 34) Madras, Oregon
Bats: Left Throws: Left MLB debut June 30, 2007, for the Boston Red Sox MLB statistics (through 2017 season) Batting average. 284 Home runs 104 Runs batted in
512 Stolen bases 343 Teams Boston Red Sox (2007 -- 2013) New York Yankees (2014 -- 2017) Career highlights and awards 2 × World Series champion (2007, 2013) All
- Star (2011) Gold Glove Award (2011) Silver Slugger Award (2011) AL Comeback Player of the Year (2011) 3 × AL stolen base leader (2008, 2009, 2013) 30 -- 30
club (2011)
</item 8>

<item 9>
Curtis Granderson
Curtis Granderson Granderson with the Toronto Blue Jays in 2018 Toronto Blue Jays -- No. 18 Outfielder Born: (1981 - 03 - 16) March 16, 1981 (age 37) Blue
Island, Illinois Bats: Left Throws: Right MLB debut September 13, 2004, for the Detroit Tigers MLB statistics (through July 7, 2018) Batting average. 252 Hits
1,711 Home runs 328 Runs batted in 893 Runs 1,145 Stolen bases 152 Teams Detroit Tigers (2004 -- 2009) New York Yankees (2010 -- 2013) New York Mets (2014 --
2017) Los Angeles Dodgers (2017) Toronto Blue Jays (2018 -- present) Career highlights and awards 3 × All - Star (2009, 2011, 2012) Silver Slugger Award (2011)
AL RBI leader (2011) Roberto Clemente Award (2016) 2 × Marvin Miller Man of the Year Award (2009, 2016)
</item 9>

<item 10>
New York Yankees
During the off - season, the Yankees retooled their roster with several star free agent acquisitions, including CC Sabathia, Mark Teixeira, and A.J. Burnett. At
the beginning of the 2009 season, the Yankees opened the new Yankee Stadium, located just a block north on River Avenue from their former home. The Yankees set
a major league record by playing error - free ball for 18 consecutive games from May 14 to June 1, 2009. The Yankees finished first in the AL East. In the ALDS
they defeated the Twins in a sweep before moving on to the ALCS where the Yankees defeated Angels in six games. They defeated the defending champions, the
Philadelphia Phillies, in Game 6 of the World Series 7 -- 3, to take the series 4 -- 2, their 27th World Series title.
</item 10>
=== END ITEM id=b271cc3627e6a6ef ===
