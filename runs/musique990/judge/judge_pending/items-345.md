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

=== ITEM id=9cefcc884b26348c ===
Gold sentences and facts:
Sentence 0: Alluvial was sired by U.S. Racing Hall of Fame inductee Buckpasser, who in turn was sired by the 1953 United States Horse of the Year, Tom Fool, out of the Hill Prince mare Bayou. Alluvial was a half-sister, through Bayou, to the graded stakes race winning filly Batteur, who won the Santa Monica Handicap, Santa Margarita Handicap, Santa Maria Handicap, and Santa Barbara Handicap, as well as the New York Handicap.
  Fact 0.0: Alluvial was sired by U.S. Racing Hall of Fame inductee Buckpasser.
  Fact 0.1: Buckpasser was sired by Tom Fool.
  Fact 0.2: Tom Fool was the 1953 United States Horse of the Year.
  Fact 0.3: Buckpasser was out of the Hill Prince mare Bayou.
  Fact 0.4: Alluvial was a half-sister, through Bayou, to the graded stakes race winning filly Batteur.
  Fact 0.5: Batteur won the Santa Monica Handicap, Santa Margarita Handicap, Santa Maria Handicap, and Santa Barbara Handicap.
  Fact 0.6: Batteur won the New York Handicap.
Sentence 1: Immaculately bred, Tompion was the son of the Hall of Fame horse Tom Fool. His damsire was Count Fleet, the 1943 U.S. Triple Crown champion. During his racing career he was owned by Cornelius Vanderbilt Whitney and trained by Robert L. Wheeler.
  Fact 1.0: Tompion was immaculately bred.
  Fact 1.1: Tompion was the son of the Hall of Fame horse Tom Fool.
  Fact 1.2: Tompion's damsire was Count Fleet.
  Fact 1.3: Count Fleet was the 1943 U.S. Triple Crown champion.
  Fact 1.4: During his racing career, Tompion was owned by Cornelius Vanderbilt Whitney.
  Fact 1.5: During his racing career, Tompion was trained by Robert L. Wheeler.

Retrieved items:
<item 1>
Aeson
During Jason's absence, Pelias intended to kill Aeson. However, Aeson committed suicide by drinking bull's blood. His wife killed herself as well, and Pelias
murdered their infant son Promachus.
</item 1>

<item 2>
John, King of England
Henry II wanted to secure the southern borders of Aquitaine and decided to betroth his youngest son to Alais, the daughter and heiress of Humbert III of Savoy.
As part of this agreement John was promised the future inheritance of Savoy, Piedmont, Maurienne, and the other possessions of Count Humbert. For his part in
the potential marriage alliance, Henry II transferred the castles of Chinon, Loudun and Mirebeau into John's name; as John was only five years old his father
would continue to control them for practical purposes. Henry the Young King was unimpressed by this; although he had yet to be granted control of any castles in
his new kingdom, these were effectively his future property and had been given away without consultation. Alais made the trip over the Alps and joined Henry
II's court, but she died before marrying John, which left the prince once again without an inheritance.
</item 2>

<item 3>
Vincent Voiture
Vincent Voiture (24 February 1597 – 26 May 1648), French poet and writer of prose, was the son of a rich wine merchant of Amiens. He was introduced by a
schoolfellow, the count Claude d'Avaux, to Gaston, Duke of Orléans, and accompanied him to Brussels and Lorraine on diplomatic missions.
</item 3>

<item 4>
Marius Pontmercy
Marius Pontmercy () is a fictional character, one of the protagonists of Victor Hugo’s 1862 novel "Les Misérables". He is a young student, and the suitor of
Cosette. Believing Cosette lost to him, and determined to die, he joins the revolutionary association Friends of the ABC, which he associates with, but is not a
part of, as they take part in the 1832 June Rebellion. Facing death in the fight, his life is saved by Jean Valjean, and he subsequently weds Cosette, a young
woman whom Valjean had raised as his own.
</item 4>

<item 5>
Alice Clere
Alice Clere (died 1538) was the daughter of Sir William Boleyn and his wife Margaret Ormond (otherwise Butler), the daughter and co-heiress of Thomas Butler,
7th Earl of Ormond. Alice was thus the sister of Thomas Boleyn, 1st Earl of Wiltshire, and the aunt of King Henry VIII's second Queen, Anne Boleyn.
</item 5>

<item 6>
Arthur B. Hancock
Arthur Boyd Hancock (June 26, 1875 - April 1, 1957) was an American breeder of Thoroughbred racehorses who established the renowned Claiborne Farm in Paris,
Kentucky.
</item 6>

<item 7>
John, King of England
The character of John's relationship with his second wife, Isabella of Angoulême, is unclear. John married Isabella whilst she was relatively young – her exact
date of birth is uncertain, and estimates place her between at most 15 and more probably towards nine years old at the time of her marriage.[nb 15] Even by the
standards of the time, Isabella was married whilst very young. John did not provide a great deal of money for his wife's household and did not pass on much of
the revenue from her lands, to the extent that historian Nicholas Vincent has described him as being "downright mean" towards Isabella. Vincent concluded that
the marriage was not a particularly "amicable" one. Other aspects of their marriage suggest a closer, more positive relationship. Chroniclers recorded that John
had a "mad infatuation" with Isabella, and certainly John had conjugal relationships with Isabella between at least 1207 and 1215; they had five children. In
contrast to Vincent, historian William Chester Jordan concludes that the pair were a "companionable couple" who had a successful marriage by the standards of
the day.
</item 7>

<item 8>
Ahmose-Henuttamehu
Ahmose-Henuttamehu was a daughter of Pharaoh Seqenenre Tao by his sister-wife Ahmose Inhapy. She was probably married to her half-brother Pharaoh Ahmose I,
since her titles include King’s Wife ("hmt-nisw"), Great King’s Wife ("hmt-niswt-wrt"), King’s Daughter ("s3t-niswt") and King’s Sister ("snt-niswt").
Ahmose-Henuttamehu was a half-sister to the Great Royal Wife and God's Wife of Amun Ahmose-Nefertari.
</item 8>

<item 9>
Gallant Fox
Gallant Fox, a bay horse with a white blaze, was foaled at Claiborne Farm in Paris, Kentucky, and was one of many leading American racehorses sired by the
French-bred stallion Sir Gallahad III. His dam was the mare Marguerite, who also produced Gallant Fox's full brother Fighting Fox, whose wins included the Grand
Union Hotel Stakes, the Wood Memorial Stakes, and the Carter Handicap. Owned by the Belair Stud of Collington, Maryland, Gallant Fox was trained by "Sunny Jim"
Fitzsimmons and ridden in his major victories by Earl Sande.
</item 9>

<item 10>
Alluvial (horse)
Alluvial was sired by U.S. Racing Hall of Fame inductee Buckpasser, who in turn was sired by the 1953 United States Horse of the Year, Tom Fool, out of the Hill
Prince mare Bayou. Alluvial was a half-sister, through Bayou, to the graded stakes race winning filly Batteur, who won the Santa Monica Handicap, Santa
Margarita Handicap, Santa Maria Handicap, and Santa Barbara Handicap, as well as the New York Handicap.
</item 10>

<item 11>
Tom Hagen
Thomas ``Tom ''Hagen is a fictional character in Mario Puzo's novel Godfather and Francis Ford Coppola's films The Godfather and The Godfather Part II. He is
portrayed by Robert Duvall in the films.
</item 11>

<item 12>
Donkey
A male donkey or ass is called a jack, a female a jenny or jennet; a young donkey is a foal. Jack donkeys are often used to mate with female horses to produce
mules; the biological ``reciprocal ''of a mule, from a stallion and jenny as its parents instead, is called a hinny.
</item 12>

<item 13>
Theo Carver
The character was created by then head writer Dena Higley and introduced as the newborn son of Salem's mayor Abe Carver and his doctor wife, Lexie Carver. Child
actors, Chase and Tyler Johnson appeared in the role from 2003 to 2004, Kavi Faquir from 2006 to 2007, and Amyrh Harris in 2007. In 2008, child actor Terrell
Ransom, Jr. stepped into the role as the character was diagnosed with autism. Theo's autism diagnosis proved to be the character's most significant storyline as
well as his close friendship with Ciara Brady. Ransom was beloved by fans and critics and also earned two Young Artist Award nominations for his portrayal of
Theo.
</item 13>

<item 14>
William Boleyn
Sir William Boleyn (1451 – 10 October 1505) was the son of Sir Geoffrey Boleyn, a wealthy mercer and Lord Mayor of London, and his wife, Anne Hoo. He was the
father of Thomas Boleyn, 1st Earl of Wiltshire, and the paternal grandfather of King Henry VIII's second Queen, Anne Boleyn.
</item 14>

<item 15>
Tompion
Immaculately bred, Tompion was the son of the Hall of Fame horse Tom Fool. His damsire was Count Fleet, the 1943 U.S. Triple Crown champion. During his racing
career he was owned by Cornelius Vanderbilt Whitney and trained by Robert L. Wheeler.
</item 15>

<item 16>
Henri-Nompar de Caumont, duc de La Force
Henri-Nompar de Caumont, duc de La Force (1582 – January 1678) was Duc de La Force and peer of France. He was the son of Marshal of France, Jacques-Nompar de
Caumont, duc de La Force and Charlotte de Gontaut, daughter of Marshal Armand de Gontaut, baron de Biron. First marquis de Castelnau, later Duc de La Force
after the death of his brother, he served King Louis XIII on many occasions in the army, under his father, as Maréchal-de-camp.
</item 16>

<item 17>
Portrait of Lavinia Vecellio
Portrait of Lavinia Vecellio is a c.1545 portrait by Tiziano Vecellio (Titian) of his daughter Lavinia. This oil on wood painting is held in the Museo di
Capodimonte, Naples.
</item 17>

<item 18>
The Prince and the Pauper
The Prince and the Pauper is a novel by American author Mark Twain. It was first published in 1881 in Canada, before its 1882 publication in the United States.
The novel represents Twain's first attempt at historical fiction. Set in 1547, it tells the story of two young boys who are identical in appearance: Tom Canty,
a pauper who lives with his abusive father in Offal Court off Pudding Lane in London, and Prince Edward, son of King Henry VIII.
</item 18>

<item 19>
Peregrine White
Peregrine White (c. November 20, 1620 -- July 20, 1704) was the first baby boy born on the Mayflower in the harbor of Massachusetts, the second baby born on the
Mayflower's historic voyage, and the first known English child born to the Pilgrims in America. His parents, William White and his pregnant wife Susanna, with
their son Resolved White and two servants, came on the Pilgrim ship Mayflower in 1620. Peregrine White was born while the Mayflower lay at anchor in the harbor
at Cape Cod. In later life he became a person of note in Plymouth Colony, active in both military and government affairs.
</item 19>

<item 20>
Tom Browne (trumpeter)
Tom Browne (born October 30, 1954 in Queens, New York, United States) is an American jazz trumpeter, who rose to prominence first through his early work with
Sonny Fortune, and scored two major hits in 1980 and 1981: the No. 1 US "Billboard" R&B single "Funkin' for Jamaica (N.Y.)" and the No. 4 US R&B single, "Thighs
High (Grip Your Hips and Move)". Later in 1982 he released a minor hit called, "Fungi Mama (bebopafunkadiscolypso)" which was also recorded on the Arista record
label. It reached number 58 in the UK chart.
</item 20>
=== END ITEM id=9cefcc884b26348c ===

=== ITEM id=3a7e6c062626a3b4 ===
Gold sentences and facts:
Sentence 0: As of November 2008, there is only one person on death row facing capital punishment who has not been convicted of murder. Demarcus Sears remains under a death sentence in Georgia for the crime of "kidnapping with bodily injury." Sears was convicted in 1986 for the kidnapping and bodily injury of victim Gloria Ann Wilbur. Wilbur was kidnapped and beaten in Georgia, raped in Tennessee, and murdered in Kentucky. Sears was never charged with the murder of Wilbur in Kentucky, but was sentenced to death by a jury in Georgia for "kidnapping with bodily injury."
  Fact 0.0: As of November 2008, there is only one person on death row facing capital punishment who has not been convicted of murder.
  Fact 0.1: Demarcus Sears remains under a death sentence in Georgia.
  Fact 0.2: Demarcus Sears's death sentence is for the crime of kidnapping with bodily injury.
  Fact 0.3: Demarcus Sears was convicted in 1986 for the kidnapping and bodily injury of victim Gloria Ann Wilbur.
  Fact 0.4: Gloria Ann Wilbur was kidnapped and beaten in Georgia.
  Fact 0.5: Gloria Ann Wilbur was raped in Tennessee.
  Fact 0.6: Gloria Ann Wilbur was murdered in Kentucky.
  Fact 0.7: Demarcus Sears was never charged with the murder of Gloria Ann Wilbur in Kentucky.
  Fact 0.8: Demarcus Sears was sentenced to death by a jury in Georgia for kidnapping with bodily injury.
Sentence 1: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina. The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in his memory.
  Fact 1.0: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark.
  Fact 1.1: Fort Hill is on the Clemson University campus in Clemson, South Carolina.
  Fact 1.2: Fort Hill was the home from 1825 to 1850 of John C. Calhoun, a leading national politician of the period.
  Fact 1.3: Fort Hill is now a museum and library maintained in John C. Calhoun's memory.
Sentence 2: College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
  Fact 2.0: The comparison is between Clemson University and the University of South Carolina.
  Fact 2.1: Clemson University is located in Clemson; the University of South Carolina is located in Columbia.
  Fact 2.2: Clemson University has 23,406 students; the University of South Carolina has 34,618 students.
  Fact 2.3: Clemson University's school colors are Clemson Orange and Regalia; the University of South Carolina's are Garnet and Black.
  Fact 2.4: Clemson University's nickname is Tigers; the University of South Carolina's nickname is Gamecocks.
  Fact 2.5: Clemson University's mascot is The Tiger and The Tiger Cub; the University of South Carolina's mascot is Cocky.
  Fact 2.6: Clemson University has 5 national championships; the University of South Carolina has 10.
Sentence 3: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed suit a couple weeks later. Kuninch did not leave the race officially until July.
  Fact 3.0: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries.
  Fact 3.1: In March's Super Tuesday, Kerry won the Minnesota caucuses.
  Fact 3.2: Dean had withdrawn from the race two weeks earlier.
  Fact 3.3: Dean won his home state of Vermont despite having withdrawn from the race.
  Fact 3.4: Edwards finished only slightly behind Kerry in Georgia.
  Fact 3.5: Edwards failed to win a single state other than South Carolina.
  Fact 3.6: Edwards chose to withdraw from the presidential race.
  Fact 3.7: Sharpton followed suit a couple weeks later.
  Fact 3.8: Kuninch did not leave the race officially until July.

Retrieved items:
<item 1>
Capital punishment in the United States
As of November 2008, there is only one person on death row facing capital punishment who has not been convicted of murder. Demarcus Sears remains under a death
sentence in Georgia for the crime of "kidnapping with bodily injury." Sears was convicted in 1986 for the kidnapping and bodily injury of victim Gloria Ann
Wilbur. Wilbur was kidnapped and beaten in Georgia, raped in Tennessee, and murdered in Kentucky. Sears was never charged with the murder of Wilbur in Kentucky,
but was sentenced to death by a jury in Georgia for "kidnapping with bodily injury."
</item 1>

<item 2>
Clemson–South Carolina rivalry
College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia
Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
</item 2>

<item 3>
Wes Schulmerich
Edward Wesley Schulmerich (August 21, 1901 – June 26, 1985) was an American Major League Baseball player from the state of Oregon. A native of the state, he
played baseball and football at what is now Oregon State University where he participated in three sports. On the football team, he played three positions and
earned the nickname of Ironhorse and all-conference honors. In baseball, he was a right-handed outfielder and after leaving school started his professional
career in the minor leagues. Schulmerich then became the first player from the school to make it to the Major Leagues, playing for three teams in the early
1930s. He is a member of the Oregon State University Sports Hall of Fame and the Oregon Sports Hall of Fame.
</item 3>

<item 4>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 4>

<item 5>
United States v. Seale
United States v. Seale is a federal criminal case in the United States, in which Ku Klux Klan member James Ford Seale was prosecuted and convicted for his role
in the racially motivated murders in 1964 of two black teens.
</item 5>

<item 6>
Capital punishment in the United States
The method of execution of federal prisoners for offenses under the Violent Crime Control and Law Enforcement Act of 1994 is that of the state in which the
conviction took place. If the state has no death penalty, the judge must choose a state with the death penalty for carrying out the execution. For offenses
under the Drug Kingpin Act of 1988, the method of execution is lethal injection. The Federal Correctional Complex in Terre Haute, Indiana is currently the home
of the only death chamber for federal death penalty recipients in the United States, where inmates are put to death by lethal injection. The complex has so far
been the only location used for federal executions post-Gregg. Timothy McVeigh and Juan Garza were put to death in June 2001, and Louis Jones, Jr. was put to
death on March 18, 2003.
</item 6>

<item 7>
Capital punishment in the United States
Previous post-Furman mass clemencies took place in 1986 in New Mexico, when Governor Toney Anaya commuted all death sentences because of his personal opposition
to the death penalty. In 1991, outgoing Ohio Governor Dick Celeste commuted the sentences of eight prisoners, among them all four women on the state's death
row. And during his two terms (1979–1987) as Florida's Governor, Bob Graham, although a strong death penalty supporter who had overseen the first post-Furman
involuntary execution as well as 15 others, agreed to commute the sentences of six people on the grounds of "possible innocence" or "disproportionality."
</item 7>

<item 8>
1963 NCAA University Division Basketball Tournament
Loyola University Chicago, coached by George Ireland, won the national title with a 60 -- 58 overtime victory in the final game, over the University of
Cincinnati, coached by Ed Jucker. Art Heyman, of Duke University, was named the tournament's Most Outstanding Player. This tournament marked the last time that
a city was host to two straight Final Fours.
</item 8>

<item 9>
Furman v. Georgia
In the following four years, 37 states enacted new death penalty laws aimed at overcoming the court's concerns about arbitrary imposition of the death penalty.
Several statutes that mandated bifurcated trials, with separate guilt - innocence and sentencing phases, and imposing standards to guide the discretion of
juries and judges in imposing capital sentences, were upheld in a series of Supreme Court decisions in 1976, led by Gregg v. Georgia. Other statutes enacted in
response to Furman, such as Louisiana's which mandated imposition of the death penalty upon conviction of a certain crime, were struck down in cases of that
same year.
</item 9>

<item 10>
Capital punishment in the United States
The death penalty is sought and applied more often in some jurisdictions, not only between states but within states. A 2004 Cornell University study showed that
while 2.5 percent of murderers convicted nationwide were sentenced to the death penalty, in Nevada 6 percent were given the death penalty. Texas gave 2 percent
of murderers a death sentence, less than the national average. Texas, however, executed 40 percent of those sentenced, which was about four times higher than
the national average. California had executed only 1 percent of those sentenced.
</item 10>

<item 11>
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
</item 11>

<item 12>
2004 United States presidential election
The following week, John Edwards won the South Carolina primary and finished a strong second in Oklahoma to Clark. Lieberman dropped out of the campaign the
following day. Kerry dominated throughout February and his support quickly snowballed as he won caucuses and primaries, taking in a string of wins in Michigan,
Washington, Maine, Tennessee, Washington, D.C., Nevada, Wisconsin, Utah, Hawaii, and Idaho. Clark and Dean dropped out during this time, leaving Edwards as the
only real threat to Kerry. Kucinich and Sharpton continued to run despite poor results at the polls.
</item 12>

<item 13>
J. David Irwin
J. David Irwin (born August 9, 1939 in Minneapolis, Minnesota) is an American engineering educator and author of popular textbooks in electrical engineering and
related areas. He is the Earle C. Williams Eminent Scholar and former Electrical and Computer Engineering Department Head at Auburn University. Irwin is one of
the longest serving Department Heads of Electrical and Computer Engineering (ECE) in the world, having been appointed to lead the (then Electrical Engineering)
Department at Auburn in 1973. He had also served as President of the ECE honor society Eta Kappa Nu; President of the US National Electrical Engineering
Department Head Association; and President of two IEEE technical societies, on Industrial Electronics and on Education.
</item 13>

<item 14>
2012 NCAA Division I Men's Basketball Tournament
Kentucky defeated Kansas 67 - 59 to win their first national championship since Tubby Smith led the team there in 1998. This was Calipari's first national
championship in four trips to the Final Four, having previously gone there with Kentucky in 2011, Memphis in 2008 and Massachusetts in 1996.
</item 14>

<item 15>
Warren Hill (murderer)
Warren Hill (June 1960 – January 27, 2015) was a prisoner executed in Georgia in the United States. Hill was originally sentenced to life imprisonment for
shooting and killing his girlfriend, Myra Wright, in 1985. He was subsequently sentenced to death for killing his cellmate, Joseph Handspike. In 1990 Hill
killed Handspike in their cell by bludgeoning him to death with a wooden board studded with nails.
</item 15>

<item 16>
2004 United States presidential election
In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island
primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only
slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed
suit a couple weeks later. Kuninch did not leave the race officially until July.
</item 16>

<item 17>
Trial of Daniel Dean
The Daniel Dean Trial of Scott County, Virginia was a trial that took place in the town of Estiville (Gate City), Virginia in July 1877. What makes this trial
unique is that it was the first and only time that an individual was convicted of murder in the state of Virginia based solely on circumstantial evidence.
</item 17>

<item 18>
Frank Boyden
Frank Boyden attended Amherst College, and graduated with the class of 1902. Soon after graduation Boyden secured a position as headmaster of Deerfield Academy,
at that time a public school, largely financed by the town of Deerfield, with an enrollment of fourteen boys and girls. Boyden's style of leadership was
characterized by strong personal relations with the boys, largely built through competitive sports teams. His mentorship of students became the characteristic
elan of the school. Boyden kept his desk in the hallway of the Main Building so as to keep the pulse of the school. As headmaster, he became known for taking in
students who had been expelled from other schools. Boyden, who had seen his work at the school as a steppingstone to law school, remained the school's
headmaster for sixty-six years. Through the years Deerfield joined the ranks of elite private schools such as Exeter and Andover.
</item 18>

<item 19>
Boston
The area's many colleges and universities are active in college athletics. Four NCAA Division I members play in the city—Boston College, Boston University,
Harvard University, and Northeastern University. Of the four, only Boston College participates in college football at the highest level, the Football Bowl
Subdivision. Harvard participates in the second-highest level, the Football Championship Subdivision.
</item 19>

<item 20>
University of Pennsylvania v. Equal Employment Opportunity Commission
University of Pennsylvania v. Equal Employment Opportunity Commission, 493 U.S. 182 (1990), is a US labor law case of the US Supreme Court holding neither
common law evidentiary privilege, nor First Amendment academic freedom protects peer review materials that are relevant to charges of racial or sexual
discrimination in tenure decisions.
</item 20>
=== END ITEM id=3a7e6c062626a3b4 ===

=== ITEM id=610bd0fbc175848c ===
Gold sentences and facts:
Sentence 0: Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years. The invention of the cotton gin in 1793 revolutionized the processing of this crop, making short-staple cotton profitable. It was more easily grown in the upland areas, and cotton quickly became South Carolina's major export commodity. The Piedmont region was developed into cotton plantations, to which the sea islands and Lowcountry were already devoted. Slaves were also the primary labor force within the city, working as domestics, artisans, market workers, and laborers.
  Fact 0.0: Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years.
  Fact 0.1: The invention of the cotton gin in 1793 revolutionized the processing of cotton.
  Fact 0.2: The cotton gin made short-staple cotton profitable.
  Fact 0.3: Short-staple cotton was more easily grown in the upland areas.
  Fact 0.4: Cotton quickly became South Carolina's major export commodity.
  Fact 0.5: The Piedmont region was developed into cotton plantations, to which the sea islands and Lowcountry were already devoted.
  Fact 0.6: Slaves were the primary labor force within Charleston.
  Fact 0.7: Slaves in Charleston worked as domestics, artisans, market workers, and laborers.
Sentence 1: Forest Acres is a city in Richland County, South Carolina, United States. The population was 10,361 at the 2010 census. It is part of the Columbia, South Carolina, Metropolitan Statistical Area.
  Fact 1.0: Forest Acres is a city in Richland County, South Carolina, United States.
  Fact 1.1: The population of Forest Acres was 10,361 at the 2010 census.
  Fact 1.2: Forest Acres is part of the Columbia, South Carolina, Metropolitan Statistical Area.
Sentence 2: WWNQ is a radio station licensed to Forest Acres, South Carolina, serving the Columbia, South Carolina market. Owned by Midlands Media Group LLC, the station broadcasts a country music format branded as 94.3 The Dude.
  Fact 2.0: WWNQ is a radio station licensed to Forest Acres, South Carolina.
  Fact 2.1: WWNQ serves the Columbia, South Carolina market.
  Fact 2.2: WWNQ is owned by Midlands Media Group LLC.
  Fact 2.3: WWNQ broadcasts a country music format branded as 94.3 The Dude.
Sentence 3: Mary Chesnut's Civil War is an annotated collection of the diaries of Mary Boykin Chesnut, an upper-class planter who lived in South Carolina during the American Civil War. The diaries were extensively annotated by historian C. Vann Woodward and published by Yale University Press in 1981. For his work on the book, Woodward was awarded the 1982 Pulitzer Prize for History.
  Fact 3.0: Mary Chesnut's Civil War is an annotated collection of the diaries of Mary Boykin Chesnut.
  Fact 3.1: Mary Boykin Chesnut was an upper-class planter who lived in South Carolina during the American Civil War.
  Fact 3.2: The diaries were extensively annotated by historian C. Vann Woodward.
  Fact 3.3: The annotated diaries were published by Yale University Press in 1981.
  Fact 3.4: Woodward was awarded the 1982 Pulitzer Prize for History for his work on the book.

Retrieved items:
<item 1>
Mary's Boy Child
"Mary's Boy Child" is a 1956 Christmas song, written by Jester Hairston. It is widely performed as a Christmas carol.
</item 1>

<item 2>
Mary Chesnut's Civil War
Mary Chesnut's Civil War is an annotated collection of the diaries of Mary Boykin Chesnut, an upper-class planter who lived in South Carolina during the
American Civil War. The diaries were extensively annotated by historian C. Vann Woodward and published by Yale University Press in 1981. For his work on the
book, Woodward was awarded the 1982 Pulitzer Prize for History.
</item 2>

<item 3>
Richmond, Virginia
Richmond is located at 37°32′N 77°28′W﻿ / ﻿37.533°N 77.467°W﻿ / 37.533; -77.467 (37.538, −77.462). According to the United States Census Bureau, the city has a
total area of 62 square miles (160 km2), of which 60 square miles (160 km2) is land and 2.7 square miles (7.0 km2) of it (4.3%) is water. The city is located in
the Piedmont region of Virginia, at the highest navigable point of the James River. The Piedmont region is characterized by relatively low, rolling hills, and
lies between the low, sea level Tidewater region and the Blue Ridge Mountains. Significant bodies of water in the region include the James River, the Appomattox
River, and the Chickahominy River.
</item 3>

<item 4>
Smith Island, Maryland
Smith Island is an island on the Chesapeake Bay, on the border of Maryland and Virginia territorial waters in the United States.
</item 4>

<item 5>
Belview, Virginia
Belview is a census-designated place in Montgomery County, Virginia, just southeast of Radford Army Ammunition Plant. The population as of the 2010 Census was
891.
</item 5>

<item 6>
Colonial Heights, Tennessee
Colonial Heights is a census-designated place (CDP) in Sullivan County, Tennessee, United States. The population was 6,934 at the 2010 census. It is part of the
Kingsport–Bristol (TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area –
commonly known as the "Tri-Cities" region.
</item 6>

<item 7>
Charleston, South Carolina
Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the
post-Revolutionary years. The invention of the cotton gin in 1793 revolutionized the processing of this crop, making short-staple cotton profitable. It was more
easily grown in the upland areas, and cotton quickly became South Carolina's major export commodity. The Piedmont region was developed into cotton plantations,
to which the sea islands and Lowcountry were already devoted. Slaves were also the primary labor force within the city, working as domestics, artisans, market
workers, and laborers.
</item 7>

<item 8>
Province of Maryland
The Province of Maryland was an English and later British colony in North America that existed from 1632 until 1776, when it joined the other twelve of the
Thirteen Colonies in rebellion against Great Britain and became the U.S. state of Maryland. Its first settlement and capital was St. Mary's City, in the
southern end of St. Mary's County, which is a peninsula in the Chesapeake Bay and is also bordered by four tidal rivers.
</item 8>

<item 9>
Mecklenburg County, North Carolina
Mecklenburg County is a county located on the border in the southwestern part of the state of North Carolina, in the United States. As of the 2010 census, the
population was 919,628. It increased to 1,034,070 as of the 2015 estimate, making it the most populous county in North Carolina and the first county in the
Carolinas to surpass 1 million in population. Its county seat and largest city is Charlotte.
</item 9>

<item 10>
Keedy House
The Keedy House is a historic home located at Boonsboro, Washington County, Maryland, United States. It is a -story home, three bays wide and two deep, built of
coursed gray stone about 1790. Also on the property is a small stone bank house with a two-story porch and a small stone springhouse.
</item 10>

<item 11>
Nickelsville, Virginia
Nickelsville is a town in Scott County, Virginia, United States. The population was 383 at the 2010 census. It is part of the Kingsport–Bristol (TN)–Bristol
(VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the
"Tri-Cities" region.
</item 11>

<item 12>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 12>

<item 13>
Mary of Lancaster
Mary of Lancaster, Baroness Percy (1320 – 1 September 1362), was the youngest surviving child of Henry, 3rd Earl of Lancaster by his wife Maud Chaworth. Through
her father, she was a great-granddaughter of Henry III of England.
</item 13>

<item 14>
Richland County, South Carolina
As of the 2010 United States Census, there were 384,504 people, 145,194 households, and 89,357 families residing in the county. The population density was 507.9
inhabitants per square mile (196.1/km2). There were 161,725 housing units at an average density of 213.6 per square mile (82.5/km2). The racial makeup of the
county was 47.3% white, 45.9% black or African American, 2.2% Asian, 0.3% American Indian, 0.1% Pacific islander, 1.9% from other races, and 2.2% from two or
more races. Those of Hispanic or Latino origin made up 4.8% of the population.
</item 14>

<item 15>
Darlington United Methodist Church
Darlington United Methodist Church is located in Darlington, Maryland. It is a pre Civil War structure, built in 1852, with white siding, large windows, and
many historically original architecture. It is a church within the Baltimore Washington Conference of the United Methodist Church. It is also one of two
churches part of the Darlington Methodist Charge, the other being Dublin United Methodist Church in Street, Maryland. Prior to July 2014, the church shared
pastors with Rock Run United Methodist Church, located in nearby Level, Maryland. There was a third sister church, Thomas Run Church which closed its doors in
1945.
</item 15>

<item 16>
Crockett County
Crockett County is the name of two counties in the United States, both named for frontiersman and politician Davy Crockett:
</item 16>

<item 17>
History of Maryland
The recorded history of Maryland dates back to when Europeans began exploring the area, starting with the Italian / Venetian John Cabot (c. 1450 -- c. 1500),
exploring the coast of the continent of North America for England in 1498. The first European settlements were made in 1634, when the English arrived in
significant numbers and created a permanent colony. Maryland was notable for having been established with religious freedom for Roman Catholics. Like other
colonies of the Chesapeake Bay, its economy was based on tobacco as a commodity crop, cultivated primarily by African slave labor, although many young people
came from Britain as indentured servants in the early years.
</item 17>

<item 18>
New Carrollton, Maryland
New Carrollton is a city located in central Prince George's County, Maryland, in the United States. As of the 2010 U.S. Census, the population was 12,135. New
Carrollton is located east of central Washington, D.C.
</item 18>

<item 19>
Landover, Maryland
Landover is an unincorporated community and census-designated place in Prince George's County, Maryland, United States. Landover is located within very close
proximity to Washington D.C. although it does not directly border Washington D.C. unlike its neighboring communities, Chapel Oaks and Fairmount Heights, which
directly border Washington D.C. and go all the way up to/ touch the Maryland/ D.C. line. As of the 2010 census it had a population of 23,078.
</item 19>

<item 20>
Patuxent River
The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River
to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The
Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the
largest completely within the state.
</item 20>
=== END ITEM id=610bd0fbc175848c ===

=== ITEM id=f2aa6d56d494a85e ===
Gold sentences and facts:
Sentence 0: Lots More Blues, Rags and Hollers is an album by the blues trio Koerner, Ray & Glover, released in 1964.
  Fact 0.0: Lots More Blues, Rags and Hollers is an album by the blues trio Koerner, Ray & Glover.
  Fact 0.1: Lots More Blues, Rags and Hollers was released in 1964.
Sentence 1: In the Treaty of Paris after the Revolution, the British had ceded the lands between the Appalachian Mountains and the Mississippi River to the United States, without consulting the Shawnee, Cherokee, Choctaw and other smaller tribes who lived there. Because many of the tribes had fought as allies of the British, the United States compelled tribal leaders to sign away lands in postwar treaties, and began dividing these lands for settlement. This provoked a war in the Northwest Territory in which the U.S. forces performed poorly; the Battle of the Wabash in 1791 was the most severe defeat ever suffered by the United States at the hands of American Indians. President Washington dispatched a newly trained army to the region, which decisively defeated the Indian confederacy at the Battle of Fallen Timbers in 1794.
  Fact 1.0: In the Treaty of Paris after the Revolution, the British ceded the lands between the Appalachian Mountains and the Mississippi River to the United States.
  Fact 1.1: The British ceded those lands without consulting the Shawnee, Cherokee, Choctaw and other smaller tribes who lived there.
  Fact 1.2: Many of the tribes had fought as allies of the British.
  Fact 1.3: The United States compelled tribal leaders to sign away lands in postwar treaties.
  Fact 1.4: The United States began dividing these lands for settlement.
  Fact 1.5: This provoked a war in the Northwest Territory in which the U.S. forces performed poorly.
  Fact 1.6: The Battle of the Wabash in 1791 was the most severe defeat ever suffered by the United States at the hands of American Indians.
  Fact 1.7: President Washington dispatched a newly trained army to the region.
  Fact 1.8: The newly trained army decisively defeated the Indian confederacy at the Battle of Fallen Timbers in 1794.
Sentence 2: Koerner, Ray & Glover was a loose-knit group of three blues musicians from Minneapolis, Minnesota: "Spider" John Koerner on guitar and vocals, Dave "Snaker" Ray on guitar and vocals, and Tony "Little Sun" Glover on harmonica. They were notable figures of the revival of folk music and blues in the 1960s.
  Fact 2.0: Koerner, Ray & Glover was a loose-knit group of three blues musicians from Minneapolis, Minnesota.
  Fact 2.1: John 'Spider' Koerner played guitar and vocals in Koerner, Ray & Glover.
  Fact 2.2: Dave 'Snaker' Ray played guitar and vocals in Koerner, Ray & Glover.
  Fact 2.3: Tony 'Little Sun' Glover played harmonica in Koerner, Ray & Glover.
  Fact 2.4: Koerner, Ray & Glover were notable figures of the revival of folk music and blues in the 1960s.
Sentence 3: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 3.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 3.1: Minneapolis lies just north of the river's confluence with the Minnesota River.
  Fact 3.2: Minneapolis adjoins Saint Paul, the state's capital.
  Fact 3.3: Minneapolis is abundantly rich in water.
  Fact 3.4: Minneapolis has 13 lakes.
  Fact 3.5: Minneapolis has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 3.6: Minneapolis's lakes are connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway.
  Fact 3.7: Minneapolis was once the world's flour milling capital.
  Fact 3.8: Minneapolis was a hub for timber.
  Fact 3.9: The city and surrounding region is the primary business center between Chicago and Seattle.
  Fact 3.10: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 3.11: As of 2018, the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 3.12: Minneapolis is an integral link to the global economy.
  Fact 3.13: Minneapolis is categorized as a global city.

Retrieved items:
<item 1>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 1>

<item 2>
Geography of the United States
The United States shares land borders with Canada (to the north) and Mexico (to the south), and a territorial water border with Russia in the northwest, and two
territorial water borders in the southeast between Florida and Cuba, and Florida and the Bahamas. The contiguous forty-eight states are otherwise bounded by the
Pacific Ocean on the west, the Atlantic Ocean on the east, and the Gulf of Mexico to the southeast. Alaska borders the Pacific Ocean to the south, the Bering
Strait to the west, and the Arctic Ocean to the north, while Hawaii lies far to the southwest of the mainland in the Pacific Ocean.
</item 2>

<item 3>
Two Mile Square Reservation
The Two Mile Square Reservation or Two Mile Square Reserve was a tract of land in Ohio ceded by Native Americans to the United States of America in the Treaty
of Greenville in 1795. It was subsequently surveyed in a manner different from surrounding land, and lots sold to settlers.
</item 3>

<item 4>
Military history of the United States
In the Treaty of Paris after the Revolution, the British had ceded the lands between the Appalachian Mountains and the Mississippi River to the United States,
without consulting the Shawnee, Cherokee, Choctaw and other smaller tribes who lived there. Because many of the tribes had fought as allies of the British, the
United States compelled tribal leaders to sign away lands in postwar treaties, and began dividing these lands for settlement. This provoked a war in the
Northwest Territory in which the U.S. forces performed poorly; the Battle of the Wabash in 1791 was the most severe defeat ever suffered by the United States at
the hands of American Indians. President Washington dispatched a newly trained army to the region, which decisively defeated the Indian confederacy at the
Battle of Fallen Timbers in 1794.
</item 4>

<item 5>
Ohio
On February 19, 1803, U.S. President Thomas Jefferson signed an act of Congress that approved Ohio's boundaries and constitution. However, Congress had never
passed a resolution formally admitting Ohio as the 17th state. The current custom of Congress declaring an official date of statehood did not begin until 1812,
with Louisiana's admission as the 18th state. Although no formal resolution of admission was required, when the oversight was discovered in 1953, Ohio
congressman George H. Bender introduced a bill in Congress to admit Ohio to the Union retroactive to March 1, 1803, the date on which the Ohio General Assembly
first convened. At a special session at the old state capital in Chillicothe, the Ohio state legislature approved a new petition for statehood that was
delivered to Washington, D.C. on horseback. On August 7, 1953 (the year of Ohio's 150th anniversary), President Eisenhower signed a congressional joint
resolution that officially declared March 1, 1803, the date of Ohio's admittance into the Union.
</item 5>

<item 6>
Lots More Blues, Rags and Hollers
Lots More Blues, Rags and Hollers is an album by the blues trio Koerner, Ray & Glover, released in 1964.
</item 6>

<item 7>
Louisiana Purchase
In 1798, Spain revoked the treaty allowing American use of New Orleans, greatly upsetting Americans. In 1801, Spanish Governor Don Juan Manuel de Salcedo took
over from the Marquess of Casa Calvo, and restored the American right to deposit goods. However, in 1800 Spain had ceded the Louisiana territory back to France
as part of Napoleon's secret Third Treaty of San Ildefonso. The territory nominally remained under Spanish control, until a transfer of power to France on 30
November 1803, just three weeks before the formal cession of the territory to the United States on 20 December 1803. A further ceremony was held in St. Louis a
few months later partially due to winter conditions impeding the arrival of news, Upper Louisiana, regarding the New Orleans formalities. The 9 -- 10 March 1804
event is remembered as Three Flags Day.
</item 7>

<item 8>
Ohio River
The 1768 Treaty of Fort Stanwix opened Kentucky to colonial settlement and established the Ohio River as a southern boundary for American Indian territory. In
1774, the Quebec Act restored the land east of the Mississippi River and north of the Ohio River to Quebec, in effect making the Ohio the southern boundary of
Canada. This appeased the Canadien British subjects but angered the Thirteen Colonies. Lord Dunmore's War south of the Ohio river also contributed to giving the
land north to Quebec to stop further encroachment of the British colonials on native land. During the American Revolution, in 1776 the British military engineer
John Montrésor created a map of the river showing the strategic location of Fort Pitt, including specific navigational information about the Ohio River's rapids
and tributaries in that area. However, the Treaty of Paris (1783) gave the entire Ohio Valley to the United States.
</item 8>

<item 9>
Missouri
Missouri is landlocked and borders eight different states as does its neighbor, Tennessee. No state in the U.S. touches more than eight. Missouri is bounded by
Iowa on the north; by Illinois, Kentucky, and Tennessee across the Mississippi River on the east; on the south by Arkansas; and by Oklahoma, Kansas, and
Nebraska (the last across the Missouri River) on the west. Whereas the northern and southern boundaries are straight lines, the Missouri Bootheel protrudes
southerly into Arkansas. The two largest rivers are the Mississippi (which defines the eastern boundary of the state) and the Missouri River (which flows from
west to east through the state) essentially connecting the two largest metros of Kansas City and St. Louis.
</item 9>

<item 10>
Mexican Cession
The Mexican Cession of 1848 is a historical name in the United States for the region of the modern day southwestern United States that Mexico ceded to the U.S.
in the Treaty of Guadalupe Hidalgo in 1848. It had not been part of the areas east of the Rio Grande which had been claimed by the Republic of Texas, though the
Texas annexation resolution two years earlier had not specified the southern and western boundary of Texas. The Mexican Cession (529,000 sq. miles) was the
third largest acquisition of territory in US history. The largest was the Louisiana Purchase, with some 827,000 sq. miles, followed by the acquisition of Alaska
(about 586,000 sq. miles).
</item 10>

<item 11>
Tennessee
Tennessee was admitted to the Union on June 1, 1796 as the 16th state. It was the first state created from territory under the jurisdiction of the United States
federal government. Apart from the former Thirteen Colonies only Vermont and Kentucky predate Tennessee's statehood, and neither was ever a federal territory.
The state boundaries, according to the Constitution of the State of Tennessee, Article I, Section 31, stated that the beginning point for identifying the
boundary was the extreme height of the Stone Mountain, at the place where the line of Virginia intersects it, and basically ran the extreme heights of mountain
chains through the Appalachian Mountains separating North Carolina from Tennessee past the Indian towns of Cowee and Old Chota, thence along the main ridge of
the said mountain (Unicoi Mountain) to the southern boundary of the state; all the territory, lands and waters lying west of said line are included in the
boundaries and limits of the newly formed state of Tennessee. Part of the provision also stated that the limits and jurisdiction of the state would include
future land acquisition, referencing possible land trade with other states, or the acquisition of territory from west of the Mississippi River.
</item 11>

<item 12>
Treaty
In the United States, the term "treaty" has a different, more restricted legal sense than exists in international law. United States law distinguishes what it
calls treaties from executive agreement, congressional-executive agreements, and sole executive agreements. All four classes are equally treaties under
international law; they are distinct only from the perspective of internal American law. The distinctions are primarily concerning their method of approval.
Whereas treaties require advice and consent by two-thirds of the Senators present, sole executive agreements may be executed by the President acting alone. Some
treaties grant the President the authority to fill in the gaps with executive agreements, rather than additional treaties or protocols. And finally,
congressional-executive agreements require majority approval by both the House and the Senate, either before or after the treaty is signed by the President.
</item 12>

<item 13>
Panama Canal Zone
The Panamanians were minded to disavow the treaty, but Bunau - Varilla told the new government that if Panama did not agree, the United States would withdraw
its protection and make the best terms it could with Colombia. The Panamanians agreed, even adding a provision to the new constitution, at US request, allowing
the larger nation to intervene to preserve public order.
</item 13>

<item 14>
French and Indian War
The outcome was one of the most significant developments in a century of Anglo - French conflict. France ceded to Great Britain its territory east of the
Mississippi. It ceded French Louisiana west of the Mississippi River (including New Orleans) to its ally Spain in compensation for Spain's loss to Britain of
Florida. (Spain had ceded Florida to Britain in exchange for the return of Havana, Cuba.) France's colonial presence north of the Caribbean was reduced to the
islands of Saint Pierre and Miquelon, confirming Great Britain's position as the dominant colonial power in eastern North America.
</item 14>

<item 15>
Territorial evolution of the United States
Regarding internal borders, while territories could shift wildly in size, once established a state has commonly remained within its borders, barring small
changes due to river shifts. Only four states - Maine, Kentucky, Vermont, and West Virginia - have been created from land claimed by another state; all of the
others were created from territories or directly from acquisitions. The last state of the contiguous United States, commonly called the ``lower 48, ''was
admitted in 1912; the fiftieth and most recent state was admitted in 1959.
</item 15>

<item 16>
American Indian Wars
When the British made peace with the Americans in the Treaty of Paris (1783), they ceded a vast amount of Native American territory (without the consent of the
indigenous peoples) to the United States. The United States treated the Native Americans who had fought with the British as enemy allies, a conquered people who
had lost their land. The federal government of the United States was eager to expand, and the national government did so by purchasing Native American land in
treaties and through warfare.
</item 16>

<item 17>
Louisiana Purchase
A dispute soon arose between Spain and the United States regarding the extent of Louisiana. The territory's boundaries had not been defined in the 1762 Treaty
of Fontainebleau that ceded it from France to Spain, nor in the 1801 Third Treaty of San Ildefonso ceding it back to France, nor the 1803 Louisiana Purchase
agreement ceding it to the United States.
</item 17>

<item 18>
Blues
The bassist and prolific songwriter and composer Willie Dixon played a major role on the Chicago blues scene. He composed and wrote many standard blues songs of
the period, such as ``Hoochie Coochie Man '',`` I Just Want to Make Love to You'' (both penned for Muddy Waters) and, ``Wang Dang Doodle ''and`` Back Door Man''
for Howlin 'Wolf. Most artists of the Chicago blues style recorded for the Chicago - based Chess Records and Checker Records labels. Smaller blues labels of
this era included Vee - Jay Records and J.O.B. Records. During the early 1950s, the dominating Chicago labels were challenged by Sam Phillips' Sun Records
company in Memphis, which recorded B.B. King and Howlin 'Wolf before he moved to Chicago in 1960. After Phillips discovered Elvis Presley in 1954, the Sun label
turned to the rapidly expanding white audience and started recording mostly rock' n 'roll.
</item 18>

<item 19>
Territorial evolution of the United States
Regarding internal borders, while territories could shift wildly in size, once established a state has commonly remained within its borders, barring small
changes due to river shifts. Only four states -- Maine, Kentucky, Vermont, and West Virginia -- have been created from land claimed by another state; all of the
others were created from territories or directly from acquisitions. The last state of the contiguous United States, commonly called the ``lower 48, ''was
admitted in 1912; the fiftieth and most recent state was admitted in 1959.
</item 19>

<item 20>
Louisiana Purchase
The Kingdom of France controlled the Louisiana territory from 1699 until it was ceded to Spain in 1762. In 1800, Napoleon, then the First Consul of the French
Republic, hoping to re-establish an empire in North America, regained ownership of Louisiana. However, France's failure to put down the revolt in Saint -
Domingue, coupled with the prospect of renewed warfare with the United Kingdom, prompted Napoleon to sell Louisiana to the United States to fund his military.
The Americans originally sought to purchase only the port city of New Orleans and its adjacent coastal lands, but quickly accepted the bargain. The Louisiana
Purchase occurred during the term of the third President of the United States, Thomas Jefferson. Before the purchase was finalized, the decision faced
Federalist Party opposition; they argued that it was unconstitutional to acquire any territory. Jefferson agreed that the U.S. Constitution did not contain
explicit provisions for acquiring territory, but he asserted that his constitutional power to negotiate treaties was sufficient.
</item 20>
=== END ITEM id=f2aa6d56d494a85e ===
