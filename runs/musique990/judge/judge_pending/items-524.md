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

This file has 7 items.

=== ITEM id=057602e789741b44 ===
Gold sentences and facts:
Sentence 0: Other states with long histories of no death penalty include Wisconsin (the only state with only one execution), Rhode Island (although later reintroduced, it was unused and abolished again), Maine, North Dakota, Minnesota, West Virginia, Iowa, and Vermont. The District of Columbia has also abolished the death penalty; it was last used in 1957. Oregon abolished the death penalty through an overwhelming majority in a 1964 public referendum but reinstated it in a 1984 joint death penalty/life imprisonment referendum by an even higher margin after a similar 1978 referendum succeeded but was not implemented due to judicial rulings.
  Fact 0.0: Other states with long histories of no death penalty include Wisconsin, Rhode Island, Maine, North Dakota, Minnesota, West Virginia, Iowa, and Vermont.
  Fact 0.1: Wisconsin is the only state with only one execution.
  Fact 0.2: Rhode Island's death penalty was later reintroduced but went unused and was abolished again.
  Fact 0.3: The District of Columbia has abolished the death penalty.
  Fact 0.4: The District of Columbia last used the death penalty in 1957.
  Fact 0.5: Oregon abolished the death penalty through an overwhelming majority in a 1964 public referendum.
  Fact 0.6: Oregon reinstated the death penalty in a 1984 joint death penalty/life imprisonment referendum by an even higher margin.
  Fact 0.7: A similar 1978 referendum in Oregon succeeded but was not implemented due to judicial rulings.
Sentence 1: The Socialist Party of Oregon in Columbia County, Oregon began around the First Red Scare. The first year (1914) it went mainstream, the Socialist party had 27 more registered members than the Prohibition Party, who were some members of the Suffrage movement. The Socialist party was similar to the Progressive Party in the county, as it tried from the outskirts of government to make change. While Socialism failed its first year, it still received attention from the press who was aware of the October Revolution (1918) in Russia (Now the Soviet Union) by a similarly named government led by Vladimir Lenin.
  Fact 1.0: The Socialist Party of Oregon is in Columbia County, Oregon.
  Fact 1.1: The Socialist Party of Oregon began around the First Red Scare.
  Fact 1.2: The Socialist Party went mainstream in its first year, 1914.
  Fact 1.3: In 1914, the Socialist Party had 27 more registered members than the Prohibition Party.
  Fact 1.4: The Prohibition Party members were some members of the Suffrage movement.
  Fact 1.5: The Socialist Party was similar to the Progressive Party in the county.
  Fact 1.6: The Socialist Party tried to make change from the outskirts of government.
  Fact 1.7: Socialism failed in its first year.
  Fact 1.8: Socialism still received attention from the press.
  Fact 1.9: The press was aware of the October Revolution (1918) in Russia (now the Soviet Union).
  Fact 1.10: The October Revolution was carried out by a similarly named government led by Vladimir Lenin.
Sentence 2: Kashinka Hollow is a tributary of East Branch Briar Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Briar Creek Township. Its watershed has an area of . The median pH of the stream is 7.565. It has the lowest visual assessment score of any stream in the Briar Creek watershed. The stream's watershed lies over limestone, shale, siltstone, and mudstone.
  Fact 2.0: Kashinka Hollow is a tributary of East Branch Briar Creek in Columbia County, Pennsylvania, in the United States.
  Fact 2.1: Kashinka Hollow flows through Briar Creek Township.
  Fact 2.2: Kashinka Hollow has a watershed.
  Fact 2.3: The median pH of Kashinka Hollow is 7.565.
  Fact 2.4: Kashinka Hollow has the lowest visual assessment score of any stream in the Briar Creek watershed.
  Fact 2.5: The Kashinka Hollow watershed lies over limestone, shale, siltstone, and mudstone.

Retrieved items:
<item 1>
Capital punishment in the United States
Previous post-Furman mass clemencies took place in 1986 in New Mexico, when Governor Toney Anaya commuted all death sentences because of his personal opposition
to the death penalty. In 1991, outgoing Ohio Governor Dick Celeste commuted the sentences of eight prisoners, among them all four women on the state's death
row. And during his two terms (1979–1987) as Florida's Governor, Bob Graham, although a strong death penalty supporter who had overseen the first post-Furman
involuntary execution as well as 15 others, agreed to commute the sentences of six people on the grounds of "possible innocence" or "disproportionality."
</item 1>

<item 2>
Tennessee
Capital punishment has existed in Tennessee at various times since statehood. Before 1913 the method of execution was hanging. From 1913 to 1915 there was a
hiatus on executions but they were reinstated in 1916 when electrocution became the new method. From 1972 to 1978, after the Supreme Court ruled (Furman v.
Georgia) capital punishment unconstitutional, there were no further executions. Capital punishment was restarted in 1978, although those prisoners awaiting
execution between 1960 and 1978 had their sentences mostly commuted to life in prison. From 1916 to 1960 the state executed 125 inmates. For a variety of
reasons there were no further executions until 2000. Since 2000, Tennessee has executed six prisoners and has 73 prisoners on death row (as of April 2015).
</item 2>

<item 3>
Capital punishment in the United States
The method of execution of federal prisoners for offenses under the Violent Crime Control and Law Enforcement Act of 1994 is that of the state in which the
conviction took place. If the state has no death penalty, the judge must choose a state with the death penalty for carrying out the execution. For offenses
under the Drug Kingpin Act of 1988, the method of execution is lethal injection. The Federal Correctional Complex in Terre Haute, Indiana is currently the home
of the only death chamber for federal death penalty recipients in the United States, where inmates are put to death by lethal injection. The complex has so far
been the only location used for federal executions post-Gregg. Timothy McVeigh and Juan Garza were put to death in June 2001, and Louis Jones, Jr. was put to
death on March 18, 2003.
</item 3>

<item 4>
Capital punishment in the United States
Several states have never had capital punishment, the first being Michigan, which abolished it shortly after entering the Union. (However, the United States
government executed Tony Chebatoris at the Federal Correctional Institution in Milan, Michigan in 1938.) Article 4, Section 46 of Michigan's fourth Constitution
(ratified in 1963; effective in 1964) prohibits any law providing for the penalty of death. Attempts to change the provision have failed. In 2004, a
constitutional amendment proposed to allow capital punishment in some circumstances failed to make it on the November ballot after a resolution failed in the
legislature and a public initiative failed to gather enough signatures.
</item 4>

<item 5>
Capital punishment in the United States
Other states with long histories of no death penalty include Wisconsin (the only state with only one execution), Rhode Island (although later reintroduced, it
was unused and abolished again), Maine, North Dakota, Minnesota, West Virginia, Iowa, and Vermont. The District of Columbia has also abolished the death
penalty; it was last used in 1957. Oregon abolished the death penalty through an overwhelming majority in a 1964 public referendum but reinstated it in a 1984
joint death penalty/life imprisonment referendum by an even higher margin after a similar 1978 referendum succeeded but was not implemented due to judicial
rulings.
</item 5>

<item 6>
Capital punishment in Illinois
Democratic Governor Pat Quinn signed legislation on March 9, 2011 to abolish the death penalty in Illinois to go into effect July 1, 2011, and commuted the
death sentences of the fifteen inmates on Illinois' death row to life imprisonment. Quinn was criticized for signing the bill after saying that he supported the
death penalty during the 2010 gubernatorial campaign after which he defeated the Republican candidate with 50.4% of the vote.
</item 6>

<item 7>
Capital punishment in New Zealand
Capital punishment in New Zealand first appeared in a codified form when it became a British territory in 1840, and was first employed in 1842. It was last used
in 1957, abolished for murder in 1961, and abolished altogether, including for treason, in 1989. During the period that it was in effect, 85 people were
executed.
</item 7>

<item 8>
Capital punishment in Oregon
In 1984, Measure 6 amended the state constitution to once more make the death penalty legal. Measure 7, a statutory measure passed in the same year, required a
separate sentencing hearing before a jury in cases of aggravated murder.
</item 8>

<item 9>
Capital punishment in California
On July 16, 2014, federal judge Cormac J. Carney of the United States District Court ruled that California's death penalty system is unconstitutional because it
is arbitrary and plagued with delay. The state has not executed a prisoner since 2006. The judge stated that the current system violates the Eighth Amendment's
ban on cruel and unusual punishment by imposing a sentence that ``no rational jury or legislature could ever impose: life in prison, with the remote possibility
of death. ''
</item 9>

<item 10>
Capital punishment in the United States
In New Jersey and Illinois, all death row inmates had their sentences commuted to life in prison without parole when the death penalty repeal bills were signed
into law. In Maryland, Governor Martin O'Malley commuted the state's four remaining death sentences to life in prison without parole in January 2015. While the
bill repealing capital punishment in Connecticut was not retroactive, the Connecticut Supreme Court ruled in 2015 in State v. Santiago that the legislature's
decision to prospectively abolish capital punishment rendered it an offense to "evolving standards of decency," thus commuting the sentences of the 11 men
remaining on death row to life in prison without parole. New Mexico may yet execute two condemned inmates sentenced prior to abolition, and Nebraska has ten
death row inmates who may still be executed despite abolition.
</item 10>
=== END ITEM id=057602e789741b44 ===

=== ITEM id=8276d6865cfb212d ===
Gold sentences and facts:
Sentence 0: Richard Brantley York (January 3, 1805 – October 7, 1891) was a Methodist minister and educator best known for founding and serving as president of the institution that would become Duke University, Union Institute Academy in Randolph County, North Carolina. Overall, York founded six schools.
  Fact 0.0: Richard Brantley York was born on January 3, 1805.
  Fact 0.1: Richard Brantley York died on October 7, 1891.
  Fact 0.2: Richard Brantley York was a Methodist minister and educator.
  Fact 0.3: Richard Brantley York is best known for founding and serving as president of the institution that would become Duke University, Union Institute Academy in Randolph County, North Carolina.
  Fact 0.4: Overall, Richard Brantley York founded six schools.
Sentence 1: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate. Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
  Fact 1.0: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina.
  Fact 1.1: The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818.
  Fact 1.2: The settlement's first cabin was built in 1820 by John Kelly.
  Fact 1.3: The first cabin was located at what is now the northwest corner of Second Street and Jefferson Street.
  Fact 1.4: In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities.
  Fact 1.5: Settlers came to the city from Kentucky, Virginia, and as far as North Carolina.
  Fact 1.6: By 1832, Senator Calhoun had fallen out of favor with the public.
  Fact 1.7: By 1832, the town renamed itself Springfield, after Springfield, Massachusetts.
  Fact 1.8: At that time, Springfield, Massachusetts was comparable to modern-day Silicon Valley.
  Fact 1.9: Springfield, Massachusetts was known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory.
  Fact 1.10: Springfield, Massachusetts had built itself up from frontier outpost to national power through ingenuity.
  Fact 1.11: The newly named Springfield, Illinois sought to emulate Springfield, Massachusetts.
  Fact 1.12: Kaskaskia was the first capital of the Illinois Territory from its organization in 1809.
  Fact 1.13: Kaskaskia continued as the capital through statehood in 1818 and through the first year as a state in 1819.
  Fact 1.14: Vandalia was the second state capital of Illinois from 1819 to 1839.
  Fact 1.15: Springfield became the third and current capital of Illinois in 1839.
  Fact 1.16: The designation of Springfield as capital was largely due to the efforts of Abraham Lincoln and his associates.
  Fact 1.17: Lincoln and his associates were nicknamed the 'Long Nine' for their combined height of 54 feet (16 m).
Sentence 2: Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's first capital.
  Fact 2.0: The county motto is 'Where Illinois Began.'
  Fact 2.1: The motto is owing to the county's role in the state's history.
  Fact 2.2: The county contains the historically important village of Kaskaskia.
  Fact 2.3: Kaskaskia was Illinois's first capital.
Sentence 3: WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
  Fact 3.0: WIZE (1340 AM), branded WIZE AM 1340, is a commercial radio station in Springfield, Ohio.
  Fact 3.1: WIZE is owned by iHeartMedia, Inc. as part of their Dayton cluster.
  Fact 3.2: WIZE's main format is classic country targeted towards Springfield.
  Fact 3.3: WIZE's transmitter is located in Springfield.
  Fact 3.4: WIZE's former studios are located in Springfield.

Retrieved items:
<item 1>
North Carolina
Elementary and secondary public schools are overseen by the North Carolina Department of Public Instruction. The North Carolina Superintendent of Public
Instruction is the secretary of the North Carolina State Board of Education, but the board, rather than the superintendent, holds most of the legal authority
for making public education policy. In 2009, the board's chairman also became the "chief executive officer" for the state's school system. North Carolina has
115 public school systems, each of which is overseen by a local school board. A county may have one or more systems within it. The largest school systems in
North Carolina are the Wake County Public School System, Charlotte-Mecklenburg Schools, Guilford County Schools, Winston-Salem/Forsyth County Schools, and
Cumberland County Schools. In total there are 2,425 public schools in the state, including 99 charter schools. North Carolina Schools were segregated until the
Brown v. Board of Education trial and the release of the Pearsall Plan.
</item 1>

<item 2>
Brantley York
Richard Brantley York (January 3, 1805 – October 7, 1891) was a Methodist minister and educator best known for founding and serving as president of the
institution that would become Duke University, Union Institute Academy in Randolph County, North Carolina. Overall, York founded six schools.
</item 2>

<item 3>
York, Upper Canada
The Town of York was the second capital of the district of Upper Canada and the predecessor to Toronto (1834). It was established in 1793 by Lieutenant -
Governor John Graves Simcoe as a ``temporary ''location for the capital of Upper Canada, while he made plans to build a capital near today's London, Ontario.
Simcoe renamed the location York after Prince Frederick, Duke of York and Albany, George III's second son. Simcoe gave up his plan to build a capital at London,
and York became the permanent capital of Upper Canada on February 1, 1796. That year Simcoe returned to Britain and was temporarily replaced by Peter Russell.
</item 3>

<item 4>
North Carolina
North Carolina is home to three major league sports franchises: the Carolina Panthers of the National Football League and the Charlotte Hornets of the National
Basketball Association are based in Charlotte, while the Raleigh-based Carolina Hurricanes play in the National Hockey League. The Panthers and Hurricanes are
the only two major professional sports teams that have the same geographical designation while playing in different metropolitan areas. The Hurricanes are the
only major professional team from North Carolina to have won a league championship, having captured the Stanley Cup in 2006. North Carolina is also home to
Charlotte Hounds of the Major League Lacrosse.
</item 4>

<item 5>
2017 Raleigh mayoral election
The biennial nonpartisan election for the Mayor of Raleigh, North Carolina was held on Tuesday, Oct. 10, 2017. As no candidate won a majority of the vote in the
first round, a runoff was held on November 7, 2017, as requested by the second - place finisher, Charles Francis. Incumbent Mayor Nancy McFarlane defeated
Francis in the runoff, winning a fourth term in office.
</item 5>

<item 6>
North Carolina
In Raleigh many tourists visit the Capital, African American Cultural Complex, Contemporary Art Museum of Raleigh, Gregg Museum of Art & Design at NCSU, Haywood
Hall House & Gardens, Marbles Kids Museum, North Carolina Museum of Art, North Carolina Museum of History, North Carolina Museum of Natural Sciences, North
Carolina Sports Hall of Fame, Raleigh City Museum, J. C. Raulston Arboretum, Joel Lane House, Mordecai House, Montfort Hall, and the Pope House Museum. The
Carolina Hurricanes NHL hockey team is also located in the city.
</item 6>

<item 7>
WIZE
WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The
station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
</item 7>

<item 8>
Raleigh, North Carolina
North Carolina State University is located in southwest Raleigh where the Wolfpack competes nationally in 24 intercollegiate varsity sports as a member of the
Atlantic Coast Conference. The university's football team plays in Carter-Finley Stadium, the third largest football stadium in North Carolina, while the men's
basketball team shares the PNC Arena with the Carolina Hurricanes hockey club. The Wolfpack women's basketball, volleyball, and gymnastics as well as men's
wrestling events are held on campus at Reynolds Coliseum. The men's baseball team plays at Doak Field.
</item 8>

<item 9>
North Carolina
In 2012, the state elected a Republican Governor (Pat McCrory) and Lieutenant Governor (Dan Forest) for the first time in more than two decades, while also
giving the Republicans veto-proof majorities in both the State House of Representatives and the State Senate. Several U.S. House of Representatives seats also
flipped control, with the Republicans holding nine seats to the Democrats' four. In the 2014 mid-term elections, Republican David Rouzer won the state's Seventh
Congressional District seat, increasing the congressional delegation party split to 10-3 in favor of the GOP.
</item 9>

<item 10>
Central Prison
Central Prison is a prison operated by the North Carolina Department of Correction (NCDOC) in Raleigh, North Carolina. The prison, west of Downtown Raleigh, is
on of land and is bounded by a double wire fence with a razor ribbon on top. NCDOC describes the original building as "castle-like."
</item 10>
=== END ITEM id=8276d6865cfb212d ===

=== ITEM id=a2f78522459953b4 ===
Gold sentences and facts:
Sentence 0: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 0.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 0.1: Neighboring districts of Wittenberg are, from west clockwise, Anhalt-Bitterfeld.
  Fact 0.2: Neighboring districts of Wittenberg include the district-free city of Dessau-Roßlau.
  Fact 0.3: Neighboring districts of Wittenberg include the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg.
  Fact 0.4: Neighboring districts of Wittenberg include the district of Nordsachsen in the Free State of Saxony.
Sentence 1: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 1.0: Before Martin Luther there were significant attempts to reform the Catholic Church, such as those of Jan Hus, Peter Waldo, and John Wycliffe.
  Fact 1.1: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 1.2: Luther began by criticising the sale of indulgences.
  Fact 1.3: Luther insisted that the Pope had no authority over purgatory.
  Fact 1.4: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 1.5: The Protestant Reformation incorporated doctrinal changes including a complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 1.6: The Protestant Reformation incorporated the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 1.7: The core motivation behind the doctrinal changes of the Reformation was theological.
  Fact 1.8: Many other factors played a part in the Reformation.
  Fact 1.9: Other factors in the Reformation included the rise of nationalism.
  Fact 1.10: Other factors in the Reformation included the Western Schism, which eroded loyalty to the Papacy.
  Fact 1.11: Other factors in the Reformation included the perceived corruption of the Roman Curia.
  Fact 1.12: Other factors in the Reformation included the impact of humanism.
  Fact 1.13: Other factors in the Reformation included the new learning of the Renaissance that questioned much traditional thought.
Sentence 2: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 2.0: Martin Luther had harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints.
  Fact 2.1: Theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church.
  Fact 2.2: Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 2.3: Luther held fast to the belief that Mary was the Theotokos or Mother of God.
  Fact 2.4: Special attention is given to the assertion that Luther, some three hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view.
  Fact 2.5: Others maintain that Luther in later years changed his position on the Immaculate Conception.
  Fact 2.6: The Immaculate Conception was undefined in the Church at that time.
  Fact 2.7: Luther maintained the sinlessness of Mary throughout her life.
  Fact 2.8: Early in his life, Luther considered the Assumption of Mary an understood fact.
  Fact 2.9: Luther later stated that the Bible did not say anything about the Assumption of Mary.
  Fact 2.10: Luther later stopped celebrating the feast of the Assumption of Mary.
  Fact 2.11: Important to Luther was the belief that Mary and the saints do live on after death.
  Fact 2.12: Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics.
  Fact 2.13: Luther's views on Mary are intimately linked to his Christocentric theology and its consequences for liturgy and piety.
  Fact 2.14: Luther, while revering Mary, came to criticize the Papists for blurring the line between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature.
  Fact 2.15: Luther considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry.
  Fact 2.16: Luther's final thoughts on Marian devotion and veneration are preserved in a sermon.
  Fact 2.17: The sermon was preached at Wittenberg only a month before Luther's death.
Sentence 3: Vincentas Sladkevičius, MIC (20 August 1920 – 28 May 2000) was a Lithuanian Cardinal of the Roman Catholic Church. He served as Archbishop of Kaunas from 1989 to 1996, and was elevated to the cardinalate in 1988.
  Fact 3.0: Vincentas Sladkevičius, MIC, was born 20 August 1920 and died 28 May 2000.
  Fact 3.1: Vincentas Sladkevičius was a Lithuanian Cardinal of the Roman Catholic Church.
  Fact 3.2: Vincentas Sladkevičius served as Archbishop of Kaunas from 1989 to 1996.
  Fact 3.3: Vincentas Sladkevičius was elevated to the cardinalate in 1988.

Retrieved items:
<item 1>
Kaunas County
Kaunas County () is one of ten counties of Lithuania. It is in the centre of the country, and its capital is Kaunas. On 1 July 2010, the county administration
was abolished .
</item 1>

<item 2>
Protestantism
In European countries which were most profoundly influenced by the Reformation, Protestantism still remains the most practiced religion. These include the
Nordic countries and the United Kingdom. In other historical Protestant strongholds such as Germany, the Netherlands, Switzerland, Latvia, Estonia and Hungary,
it remains one of the most popular religions. Although Czech Republic was the site of one of the most significant pre-reformation movements, there are only few
Protestant adherents; mainly due to historical reasons like persecution of Protestants by the Catholic Habsburgs, restrictions during the Communist rule, and
also the ongoing secularization. Over the last several decades, religious practice has been declining as secularization has increased. According to a 2012 study
about Religiosity in the European Union in 2012 by Eurobarometer, Protestants made up 12% of the EU population. According to Pew Research Center, Protestants
constituted nearly one fifth (or 17.8%) of the continent's Christian population in 2010. Clarke and Beyer estimate that Protestants constituted 15% of all
Europeans in 2009, while Noll claims that less than 12% of them lived in Europe in 2010.
</item 2>

<item 3>
Slavyansky District
Slavyansky District () is an administrative district (raion), one of the thirty-eight in Krasnodar Krai, Russia. As a municipal division, it is incorporated as
Slavyansky Municipal District. It is located in the west of the krai. The area of the district is . Its administrative center is the town of Slavyansk-na-Kubani
(which is not administratively a part of the district). Population:
</item 3>

<item 4>
Spyrydon Lytvynovych
Spyrydon Lytvynovych was born on 6 December 1810 in Nadrichne, in Berezhany Raion, in Austrian Galicia (present-day Ukraine). He graduated of philosophy and
theology at the University of Lviv. He was ordained priest on 19 July 1835 and returned to Galicia where he served as preached and teacher of religion. In
February 1848 he was appointed as Greek Catholic pastor of the St. Barbara parish in Wien. Soon after he was appointed honorary Canon, and in 1852 he became the
first rector of the newly established Greek Catholic seminary.
</item 4>

<item 5>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 5>

<item 6>
Reformation
Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe --
Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences,
insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The
Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola
scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these
changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the
perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
</item 6>

<item 7>
Saulkrasti Municipality
Saulkrasti Municipality () is a municipality in Vidzeme, Latvia. The municipality was formed in 2009 by reorganization of Saulkrasti town with its countryside
territory, with the administrative centre being Saulkrasti. In 2010 Saulkrasti parish was created from the countryside territory of Saulkrasti town.
</item 7>

<item 8>
Jesus Varela
Jesus Y. Varela (December 18, 1927 – February 23, 2018) is a Filipino prelate of the Catholic Church. He became the Bishop Emeritus of the Roman Catholic
Diocese of Sorsogon on his retirement on April 16, 2003. He was appointed bishop of Sorsogon on November 27, 1980 Prior to that he served as the first ever
sitting Bishop of then Diocese of Ozamiz. He also served as the Auxiliary Bishop of the Roman Catholic Archdiocese of Zamboanga and titular Bishop of Tatilti.
</item 8>

<item 9>
Kaributas
Kaributas was born some time after 1350 (exact date is unknown) to Algirdas of Lithuania and Uliana of Tver. Born a pagan, around 1380 he was baptised in the
Orthodox rite and became the prince of Severian Novgorod. He adopted the Christian name of Dmitry and hence is sometimes referred to as Dmitry Korybut (a
combination of his Slavicised Lithuanian name Kaributas and his Christian name). He appeared in politics during the Lithuanian Civil War (1381–1384) when he
supported his brother Jogaila against his uncle Kęstutis and cousin Vytautas. In 1382 he began a rebellion in Severian Novgorod, engaging Kęstutis' forces so
that Jogaila could attack and capture lightly guarded Vilnius, capital of the Grand Duchy. He also witnessed the Treaty of Dubysa with the Teutonic Knights.
</item 9>

<item 10>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 10>

<item 11>
Dissolution of the Soviet Union
On December 7, 1989, the Communist Party of Lithuania under the leadership of Algirdas Brazauskas, split from the Communist Party of the Soviet Union and
abandoned its claim to have a constitutional ``leading role ''in politics. A smaller loyalist faction of the Communist Party, headed by hardliner Mykolas
Burokevičius, was established and remained affiliated with the CPSU. However, Lithuania's governing Communist Party was formally independent from Moscow's
control -- a first for Soviet Republics and a political earthquake that prompted Gorbachev to arrange a visit to Lithuania the following month in a futile
attempt to bring the local party back under control. The following year, the Communist Party lost power altogether in multiparty parliamentary elections which
had caused Vytautas Landsbergis to become the first non-Communist president of Lithuania since its forced incorporation into the USSR.
</item 11>

<item 12>
Dissolution of the Soviet Union
In mid-November The Shevchenko Ukrainian Language Society was officially registered. On November 19, 1989, a public gathering in Kiev attracted thousands of
mourners, friends and family to the reburial in Ukraine of three inmates of the infamous Gulag Camp No. 36 in Perm in the Ural Mountains: human-rights activists
Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn. Their remains were reinterred in Baikove Cemetery. On November 26, 1989, a day of prayer and fasting was proclaimed
by Cardinal Myroslav Lubachivsky, thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II
and Soviet President Gorbachev. On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic
congregations to register as legal organizations. The decree was proclaimed on December 1, coinciding with a meeting at the Vatican between the pope and the
Soviet president.
</item 12>

<item 13>
Zhejiang
The rapid development of religions in Zhejiang has driven the local committee of ethnic and religious affairs to enact measures to rationalise them in 2014,
variously named "Three Rectifications and One Demolition" operations or "Special Treatment Work on Illegally Constructed Sites of Religious and Folk Religion
Activities" according to the locality. These regulations have led to cases of demolition of churches and folk religion temples, or the removal of crosses from
churches' roofs and spires. An exemplary case was that of the Sanjiang Church.
</item 13>

<item 14>
Vevče
Vevče (; in older sources also "Velče") is a formerly independent settlement in the eastern part of the capital Ljubljana in central Slovenia. It was part of
the traditional region of Upper Carniola and is now included with the rest of the municipality in the Central Slovenia Statistical Region.
</item 14>

<item 15>
Mary, mother of Jesus
Protestants in general reject the veneration and invocation of the Saints.:1174 Protestants typically hold that Mary was the mother of Jesus, but was an
ordinary woman devoted to God. Therefore, there is virtually no Marian veneration, Marian feasts, Marian pilgrimages, Marian art, Marian music or Marian
spirituality in today's Protestant communities. Within these views, Roman Catholic beliefs and practices are at times rejected, e.g., theologian Karl Barth
wrote that "the heresy of the Catholic Church is its Mariology".
</item 15>

<item 16>
Mariánská Týnice
Mariánská Týnice is a former pilgrimage destination in Bohemia, now the Czech Republic, with the Baroque Church of the Annunciation and the Cistercian Provost
Office built by Jan Santini Aichel in the 18th century.
</item 16>

<item 17>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 17>

<item 18>
Vincentas Sladkevičius
Vincentas Sladkevičius, MIC (20 August 1920 – 28 May 2000) was a Lithuanian Cardinal of the Roman Catholic Church. He served as Archbishop of Kaunas from 1989
to 1996, and was elevated to the cardinalate in 1988.
</item 18>

<item 19>
Senica District
Senica District ("okres Senica") is a district in the Trnava Region of western Slovakia. The district is relatively rich in natural resources oil, gas, lignite.
It is industrial district, in the late period had been established here new industrial facilities. Senica District in its present borders had been established
in 1996. Administrative, cultural and economic center is its seat and largest town Senica. In Senica District is located spa Smrdáky and of cultural importance
is also basilica in Šaštín.
</item 19>

<item 20>
Laisvės alėja
Laisvės Alėja (literally Liberty Boulevard or Liberty Avenue) is a prominent pedestrian street in the city of Kaunas, Lithuania. It stretches between the
St. Michael the Archangel's Byzantine-style church to the Central Post Office and Tadas Ivanauskas Zoological Museum, around the Kaunas Old Town, the oldest
section of Kaunas. For a long time it was the main commercial district of Kaunas.
</item 20>
=== END ITEM id=a2f78522459953b4 ===

=== ITEM id=928f7138b53ccd5d ===
Gold sentences and facts:
Sentence 0: Prague underground was an underground culture developed in Prague, Czechoslovakia in the late 1960s and 1970s during the Normalization period. The movement was characterized by resistance against conformity, conventions, and consumerism. Because of its non-conformity, it had serious problems with the communist regime which considered it as a political opposition.
  Fact 0.0: Prague underground was an underground culture developed in Prague, Czechoslovakia.
  Fact 0.1: Prague underground developed in the late 1960s and 1970s.
  Fact 0.2: Prague underground developed during the Normalization period.
  Fact 0.3: The Prague underground movement was characterized by resistance against conformity, conventions, and consumerism.
  Fact 0.4: Because of its non-conformity, Prague underground had serious problems with the communist regime.
  Fact 0.5: The communist regime considered Prague underground a political opposition.
Sentence 1: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
  Fact 1.0: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice.
  Fact 1.1: Tito's 1968 offer to Alexander Dubček was for help in facing down the Soviets, if Dubček needed it.
  Fact 1.2: In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović.
  Fact 1.3: The April 1969 removals came in the aftermath of the invasion of Czechoslovakia.
  Fact 1.4: The April 1969 removals were due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
Sentence 2: Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments. For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala under Kjell Eugenio Laugerud García.
  Fact 2.0: Because of its neutrality, Yugoslavia would often be rare among Communist countries in having diplomatic relations with right-wing, anti-Communist governments.
  Fact 2.1: Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay.
  Fact 2.2: One notable exception to Yugoslavia's neutral stance toward anti-communist countries was Chile under Pinochet.
  Fact 2.3: Yugoslavia was one of many countries which severed diplomatic relations with Chile after Salvador Allende was overthrown.
  Fact 2.4: Yugoslavia provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala under Kjell Eugenio Laugerud García.
Sentence 3: In the American Old West, policing was often of very poor quality.[citation needed] The Army often provided some policing alongside poorly resourced sheriffs and temporarily organized posses.[citation needed] Public organizations were supplemented by private contractors, notably the Pinkerton National Detective Agency, which was hired by individuals, businessmen, local governments and the federal government. At its height, the Pinkerton Agency's numbers exceeded those of the United States Army.[citation needed]
  Fact 3.0: In the American Old West, policing was often of very poor quality.
  Fact 3.1: In the American Old West, the Army often provided some policing alongside poorly resourced sheriffs and temporarily organized posses.
  Fact 3.2: In the American Old West, public organizations were supplemented by private contractors.
  Fact 3.3: The Pinkerton National Detective Agency was a private contractor in the American Old West.
  Fact 3.4: The Pinkerton National Detective Agency was hired by individuals, businessmen, local governments and the federal government.
  Fact 3.5: At its height, the Pinkerton Agency's numbers exceeded those of the United States Army.

Retrieved items:
<item 1>
Korean War
A major consideration was the possible Soviet reaction in the event that the US intervened. The Truman administration was fretful that a war in Korea was a
diversionary assault that would escalate to a general war in Europe once the United States committed in Korea. At the same time, "[t]here was no suggestion from
anyone that the United Nations or the United States could back away from [the conflict]". Yugoslavia–a possible Soviet target because of the Tito-Stalin
Split—was vital to the defense of Italy and Greece, and the country was first on the list of the National Security Council's post-North Korea invasion list of
"chief danger spots". Truman believed if aggression went unchecked a chain reaction would be initiated that would marginalize the United Nations and encourage
Communist aggression elsewhere. The UN Security Council approved the use of force to help the South Koreans and the US immediately began using what air and
naval forces that were in the area to that end. The Administration still refrained from committing on the ground because some advisers believed the North
Koreans could be stopped by air and naval power alone.
</item 1>

<item 2>
Modern history
In Latin America in the 1970s, leftists acquired a significant political influence which prompted the right-wing, ecclesiastical authorities and a large portion
of the individual country's upper class to support coup d'états to avoid what they perceived as a communist threat. This was further fueled by Cuban and United
States intervention which led to a political polarization. Most South American countries were in some periods ruled by military dictatorships that were
supported by the United States of America. In the 1970s, the regimes of the Southern Cone collaborated in Operation Condor killing many leftist dissidents,
including some urban guerrillas. However, by the early 1990s all countries had restored their democracies.
</item 2>

<item 3>
Dwight D. Eisenhower
In late 1954, Gen. J. Lawton Collins was made ambassador to "Free Vietnam" (the term South Vietnam came into use in 1955), effectively elevating the country to
sovereign status. Collins' instructions were to support the leader Ngo Dinh Diem in subverting communism, by helping him to build an army and wage a military
campaign. In February 1955, Eisenhower dispatched the first American soldiers to Vietnam as military advisors to Diem's army. After Diem announced the formation
of the Republic of Vietnam (RVN, commonly known as South Vietnam) in October, Eisenhower immediately recognized the new state and offered military, economic,
and technical assistance.
</item 3>

<item 4>
Dwight D. Eisenhower
Eisenhower responded to the French defeat with the formation of the SEATO (Southeast Asia Treaty Organization) Alliance with the U.K., France, New Zealand and
Australia in defense of Vietnam against communism. At that time the French and Chinese reconvened Geneva peace talks; Eisenhower agreed the U.S. would
participate only as an observer. After France and the Communists agreed to a partition of Vietnam, Eisenhower rejected the agreement, offering military and
economic aid to southern Vietnam. Ambrose argues that Eisenhower, by not participating in the Geneva agreement, had kept the U.S out of Vietnam; nevertheless,
with the formation of SEATO, he had in the end put the U.S. back into the conflict.
</item 4>

<item 5>
Modern history
The Soviet Union created the Eastern Bloc of countries that it occupied, annexing some as Soviet Socialist Republics and maintaining others as satellite states
that would later form the Warsaw Pact. The United States and various western European countries began a policy of "containment" of communism and forged myriad
alliances to this end, including NATO. Several of these western countries also coordinated efforts regarding the rebuilding of western Europe, including western
Germany, which the Soviets opposed. In other regions of the world, such as Latin America and Southeast Asia, the Soviet Union fostered communist revolutionary
movements, which the United States and many of its allies opposed and, in some cases, attempted to "roll back". Many countries were prompted to align themselves
with the nations that would later form either NATO or the Warsaw Pact, though other movements would also emerge.
</item 5>

<item 6>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 6>

<item 7>
Josip Broz Tito
Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments.
For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's
neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile
after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala
under Kjell Eugenio Laugerud García.
</item 7>

<item 8>
Dissolution of the Soviet Union
The six Warsaw Pact countries of Eastern Europe, while nominally independent, were widely recognized in the international community as the Soviet satellite
states. All had been occupied by the Soviet Red Army in 1945, had Soviet-style socialist states imposed upon them, and had very restricted freedom of action in
either domestic or international affairs. Any moves towards real independence were suppressed by military force – in the Hungarian Revolution of 1956 and the
Prague Spring in 1968. Gorbachev abandoned the oppressive and expensive Brezhnev Doctrine, which mandated intervention in the Warsaw Pact states, in favor of
non-intervention in the internal affairs of allies – jokingly termed the Sinatra Doctrine in a reference to the Frank Sinatra song "My Way".
</item 8>

<item 9>
Korean War
In contrast, the ROK Army defenders were relatively unprepared and ill-equipped. In South to the Naktong, North to the Yalu (1961), R.E. Appleman reports the
ROK forces' low combat readiness as of 25 June 1950. The ROK Army had 98,000 soldiers (65,000 combat, 33,000 support), no tanks (they had been requested from
the U.S. military, but requests were denied), and a 22-piece air force comprising 12 liaison-type and 10 AT6 advanced-trainer airplanes. There were no large
foreign military garrisons in Korea at the time of the invasion, but there were large U.S. garrisons and air forces in Japan.
</item 9>

<item 10>
Czech Republic
Czechoslovakia remained the only democracy in this part of Europe in the interwar period. However, the Czech part of Czechoslovakia was occupied by Germany in
World War II, while the Slovak region became the Slovak Republic; Czechoslovakia was liberated in 1945 by the armies of the Soviet Union and the United States.
The Czech country lost the majority of its German - speaking inhabitants after they were expelled following the war. The Communist Party of Czechoslovakia won
the 1946 elections and after the 1948 coup d'état, Czechoslovakia became a one - party communist state under Soviet influence. In 1968, increasing
dissatisfaction with the regime culminated in a reform movement known as the Prague Spring, which ended in a Soviet - led invasion. Czechoslovakia remained
occupied until the 1989 Velvet Revolution, when the communist regime collapsed and market economy was reintroduced. On 1 January 1993, Czechoslovakia peacefully
dissolved, with its constituent states becoming the independent states of the Czech Republic and Slovakia. The Czech Republic joined NATO in 1999 and the EU in
2004.
</item 10>
=== END ITEM id=928f7138b53ccd5d ===

=== ITEM id=572f0e4f0d78fd02 ===
Gold sentences and facts:
Sentence 0: Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
  Fact 0.0: Quinn was born in Green Bay, Wisconsin.
  Fact 0.1: Quinn was a realtor.
  Fact 0.2: Quinn served on the Green Bay Common Council.
  Fact 0.3: Quinn served on the Brown County, Wisconsin Board of Supervisors.
  Fact 0.4: Quinn served on the local Board of Education.
  Fact 0.5: Quinn served in the Wisconsin State Assembly from 1955 until 1973.
  Fact 0.6: Quinn was a Republican.
Sentence 1: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
  Fact 1.0: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin.
  Fact 1.1: The school district of Pulaski High School also serves parts of Shawano, Outagamie and Oconto counties.
  Fact 1.2: Pulaski High School serves students in grades 9 through 12.
  Fact 1.3: The mascot of Pulaski High School is the Red Raider.
Sentence 2: Erik Jensen (born October 11, 1980 in Appleton, Wisconsin) is a former American football tight end of the National Football League. He was drafted by the St. Louis Rams in the seventh round of the 2004 NFL Draft. He played college football at Iowa. Jensen was also a member of the San Francisco 49ers, Pittsburgh Steelers, Dallas Cowboys and Cincinnati Bengals.
  Fact 2.0: Erik Jensen was born October 11, 1980 in Appleton, Wisconsin.
  Fact 2.1: Erik Jensen is a former American football tight end of the National Football League.
  Fact 2.2: Erik Jensen was drafted by the St. Louis Rams in the seventh round of the 2004 NFL Draft.
  Fact 2.3: Erik Jensen played college football at Iowa.
  Fact 2.4: Erik Jensen was also a member of the San Francisco 49ers, Pittsburgh Steelers, Dallas Cowboys and Cincinnati Bengals.
Sentence 3: John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed by a Democrat).
  Fact 3.0: John C. Petersen was born November 2, 1842 and died July 10, 1887.
  Fact 3.1: John C. Petersen was an American butcher and farmer from Appleton, Wisconsin.
  Fact 3.2: John C. Petersen served as a member of the Wisconsin State Assembly from Outagamie County.
  Fact 3.3: John C. Petersen was elected in 1878 as a Greenbacker.
  Fact 3.4: John C. Petersen was re-elected the next year, in 1879, as a 'Greenback Democrat'.
  Fact 3.5: John C. Petersen was opposed by a Democrat in his re-election.

Retrieved items:
<item 1>
Area codes 715 and 534
North American telephone area codes 715 and 534 are state of Wisconsin area codes covering most of the northern part of the state.
</item 1>

<item 2>
Calamus, Wisconsin
Calamus is a town in Dodge County, Wisconsin, United States. The population was 1,005 at the 2000 census. The unincorporated community of South Beaver Dam is
located in the town. The unincorporated community of Lost Lake is also located partially in the town.
</item 2>

<item 3>
Wausaukee (town), Wisconsin
Wausaukee is a town in Marinette County, Wisconsin, United States. The estimated population was 573 in 2011. The Village of Wausaukee is located within the
town. The unincorporated community of Cedarville is located partially in the town.
</item 3>

<item 4>
Wojciechowice, Opatów County
Wojciechowice is a village in Opatów County, Świętokrzyskie Voivodeship, in south-central Poland. It is the seat of the gmina (administrative district) called
Gmina Wojciechowice. It lies approximately east of Opatów and east of the regional capital Kielce.
</item 4>

<item 5>
Nepeuskun, Wisconsin
Nepeuskun, sometimes called Nepeuskin is a town in Winnebago County, Wisconsin, United States. The population was 710 at the 2010 census. The unincorporated
communities of Koro and Rush Lake are located in the town.
</item 5>

<item 6>
Erik Jensen (American football)
Erik Jensen (born October 11, 1980 in Appleton, Wisconsin) is a former American football tight end of the National Football League. He was drafted by the St.
Louis Rams in the seventh round of the 2004 NFL Draft. He played college football at Iowa. Jensen was also a member of the San Francisco 49ers, Pittsburgh
Steelers, Dallas Cowboys and Cincinnati Bengals.
</item 6>

<item 7>
Aurora, Waushara County, Wisconsin
Aurora is a town in Waushara County, Wisconsin, United States. The population was 971 at the 2000 census. The unincorporated community of Auroraville is located
in the town, and the city of Berlin is adjacent to the town.
</item 7>

<item 8>
Menomonie (town), Wisconsin
Menomonie is a town in Dunn County, Wisconsin, United States. The population was 3,174 at the 2000 census. The unincorporated communities of Cedar Falls and
Irvington lie within the town, as does most of the City of Menomonie.
</item 8>

<item 9>
Hill, Wisconsin
Hill is a town in Price County, Wisconsin, United States. The population was 364 at the 2000 census. Timms Hill, the highest point in Wisconsin, is located in
the town of Hill.
</item 9>

<item 10>
Nekoosa, Wisconsin
Nekoosa is a city in Wood County, Wisconsin, United States. Its name derives from the Ho-Chunk word, "Nįįkuusra", "Nakrusa", or "Nįkusara" which translates to
"running water." The population was 2,580 at the 2010 census.
</item 10>
=== END ITEM id=572f0e4f0d78fd02 ===

=== ITEM id=031915827a8e032b ===
Gold sentences and facts:
Sentence 0: In May 1601, King James VI of Scotland attended the General Assembly of the Church of Scotland at St Columba's Church in Burntisland, Fife, at which proposals were put forward for a new translation of the Bible into English. Two years later, he ascended to the throne of England as King James I of England.
  Fact 0.0: In May 1601, King James VI of Scotland attended the General Assembly of the Church of Scotland.
  Fact 0.1: That General Assembly was held at St Columba's Church in Burntisland, Fife.
  Fact 0.2: At that General Assembly, proposals were put forward for a new translation of the Bible into English.
  Fact 0.3: Two years later, James VI ascended to the throne of England as King James I of England.
Sentence 1: Kingdom of Denmark -- Christian IV (1588 -- 1648) Duchy of Schleswig -- Christian IV (1588 -- 1648) and John Adolphus (1590 -- 1616) in condominial rule Christian IV (1588 -- 1648) and Frederick III (1616 -- 1659) in condominial rule England - James I, King of England (1603 -- 1625) France - Louis XIII, King of France (1610 -- 1643) Holy Roman Empire -- Matthias, Holy Roman Emperor (1612 -- 1619) Bremen, Prince - Archbishopric -- John Frederick, Lutheran Administrator of the Prince - Archbishopric (1596 -- 1634) Holstein, Duchy -- Christian IV (1588 -- 1648) and John Adolphus (1590 -- 1616) in condominial rule Christian IV (1588 -- 1648) and Frederick III (1616 -- 1659) in condominial rule Prince - Bishopric of Lübeck -- John Frederick, Lutheran Administrator of the Prince - Bishopric (1607 -- 1634) Ottoman (Turkish) Empire -- Ahmed I, Ottoman Sultan (1603 -- 1617) Poland - Sigismund III Vasa, King of Poland (1587 -- 1632) Russia - Michael I, Tsar of Russia (1613 -- 1645) Kingdom of Scotland -- James VI (1587 -- 1625) Kingdom of Spain and Kingdom of Portugal and the Algarves -- Philip III of Spain and II of Portugal (1598 -- 1621) Sweden - Gustavus Adolphus (1611 -- 1632) United Provinces Estates of Friesland, Groningen, Guelders, Holland, Overijssel, Utrecht, Zeeland (1581 -- 1795) Stadtholder - Maurice of Nassau, Prince of Orange, Stadtholder of Gelre, Holland, Overijssel, Utrecht and Zeeland (1585 -- 1625) Grand Pensionary of Holland - Johan van Oldenbarnevelt (1586 -- 1619) Republic of Venice -- Giovanni Bembo, Doge of Venice (1615 -- 1618)
  Fact 1.0: Kingdom of Denmark was ruled by Christian IV (1588–1648).
  Fact 1.1: Duchy of Schleswig was ruled by Christian IV (1588–1648) and John Adolphus (1590–1616) in condominial rule.
  Fact 1.2: Duchy of Schleswig was ruled by Christian IV (1588–1648) and Frederick III (1616–1659) in condominial rule.
  Fact 1.3: England was ruled by James I, King of England (1603–1625).
  Fact 1.4: France was ruled by Louis XIII, King of France (1610–1643).
  Fact 1.5: Holy Roman Empire was ruled by Matthias, Holy Roman Emperor (1612–1619).
  Fact 1.6: Bremen Prince-Archbishopric was ruled by John Frederick, Lutheran Administrator (1596–1634).
  Fact 1.7: Duchy of Holstein was ruled by Christian IV (1588–1648) and John Adolphus (1590–1616) in condominial rule.
  Fact 1.8: Duchy of Holstein was ruled by Christian IV (1588–1648) and Frederick III (1616–1659) in condominial rule.
  Fact 1.9: Prince-Bishopric of Lübeck was ruled by John Frederick, Lutheran Administrator (1607–1634).
  Fact 1.10: Ottoman (Turkish) Empire was ruled by Ahmed I, Ottoman Sultan (1603–1617).
  Fact 1.11: Poland was ruled by Sigismund III Vasa, King of Poland (1587–1632).
  Fact 1.12: Russia was ruled by Michael I, Tsar of Russia (1613–1645).
  Fact 1.13: Kingdom of Scotland was ruled by James VI (1587–1625).
  Fact 1.14: Kingdom of Spain and Kingdom of Portugal and the Algarves were ruled by Philip III of Spain and II of Portugal (1598–1621).
  Fact 1.15: Sweden was ruled by Gustavus Adolphus (1611–1632).
  Fact 1.16: United Provinces had Estates of Friesland, Groningen, Guelders, Holland, Overijssel, Utrecht and Zeeland (1581–1795).
  Fact 1.17: The Stadtholder was Maurice of Nassau, Prince of Orange, Stadtholder of Gelre, Holland, Overijssel, Utrecht and Zeeland (1585–1625).
  Fact 1.18: The Grand Pensionary of Holland was Johan van Oldenbarnevelt (1586–1619).
  Fact 1.19: Republic of Venice was ruled by Giovanni Bembo, Doge of Venice (1615–1618).

Retrieved items:
<item 1>
Bible translations into English
Partial Bible translations into languages of the English people can be traced back to the late 7th century, including translations into Old and Middle English.
More than 450 translations into English have been written.
</item 1>

<item 2>
Thomas Harrison (translator)
Thomas Harrison (1555, London – 1631) was an English Puritan scholar, a Vice-Master of Trinity College, Cambridge, and one of the translators for the King James
Version of the Bible.
</item 2>

<item 3>
Bible translations into English
Other early printed versions were the Geneva Bible (1560), notable for being the first Bible divided into verses; the Bishop's Bible (1568), which was an
attempt by Elizabeth I to create a new authorised version; and the Authorized King James Version of 1611.
</item 3>

<item 4>
King James Version
It was first printed by Robert Barker, the King's Printer, and was the third translation into English approved by the English Church authorities: The first had
been the Great Bible, commissioned in the reign of King Henry VIII (1535), and the second had been the Bishops' Bible, commissioned in the reign of Queen
Elizabeth I (1568). In January 1604, King James I convened the Hampton Court Conference, where a new English version was conceived in response to the problems
of the earlier translations perceived by the Puritans, a faction of the Church of England. The translation is noted for its ``majesty of style '', and has been
described as one of the most important books in English culture and a driving force in the shaping of the English - speaking world.
</item 4>

<item 5>
Catholic Church in England and Wales
The English Church was brought back under papal authority in 1553 and doctrinal and liturgical conformity at the beginning of the reign of Queen Mary I. The
restoration of papal authority was celebrated by the majority of the nation and enforced by the Marian persecutions against Protestants. Her harshness was a
success but at the cost of alienating a fairly large section of English society which had been moving away from some traditional Catholic devotional practices.
The English it seems were quite caught up with the reforming movement on the Continent. At the time they were neither Calvinist nor Lutheran, but certainly
leaning toward Protestantism (and by the late 16th century, were certainly Protestant).
</item 5>

<item 6>
Bible translations into English
Early Modern English Bible translations are of between about 1500 and 1800, the period of Early Modern English. This, the first major period of Bible
translation into the English language, began with the introduction of the Tyndale Bible. The first complete edition of his New Testament was in 1526. Tyndale
used the Greek and Hebrew texts of the New Testament (NT) and Old Testament (OT) in addition to Jerome's Latin translation. He was the first translator to use
the printing press -- this enabled the distribution of several thousand copies of his New Testament translation throughout England. Tyndale did not complete his
Old Testament translation. The first printed English translation of the whole bible was produced by Miles Coverdale in 1535, using Tyndale's work together with
his own translations from the Latin Vulgate or German text. After much scholarly debate it is concluded that this was printed in Antwerp and the colophon gives
the date as 4th October 1535. This first edition was adapted by Coverdale for his first ``authorised version '', known as the Great Bible, of 1539.
</item 6>

<item 7>
Bible translations into English
The first complete Roman Catholic Bible in English was the Douay -- Rheims Bible, of which the New Testament portion was published in Rheims in 1582 and the Old
Testament somewhat later in Douay in Gallicant Flanders. The Old Testament was completed by the time the New Testament was published, but due to extenuating
circumstances and financial issues was not published until nearly three decades later, in two editions, the first released in 1609, and the rest of the OT in
1610. In this version, the seven deuterocanonical books are mingled with the other books, rather than kept separate in an appendix.
</item 7>

<item 8>
King James Version
In May 1601, King James VI of Scotland attended the General Assembly of the Church of Scotland at St Columba's Church in Burntisland, Fife, at which proposals
were put forward for a new translation of the Bible into English. Two years later, he ascended to the throne of England as King James I of England.
</item 8>

<item 9>
Westminster Abbey
Until the 19th century, Westminster was the third seat of learning in England, after Oxford and Cambridge. It was here that the first third of the King James
Bible Old Testament and the last half of the New Testament were translated. The New English Bible was also put together here in the 20th century. Westminster
suffered minor damage during the Blitz on 15 November 1940.
</item 9>

<item 10>
King James Version
The King James Version (KJV), also known as the King James Bible (KJB) or simply the Authorized Version (AV), is an English translation of the Christian Bible
for the Church of England, begun in 1604 and completed / published in 1611. The books of the King James Version include the 39 books of the Old Testament, an
intertestamental section containing 14 books of the Apocrypha, and the 27 books of the New Testament.
</item 10>
=== END ITEM id=031915827a8e032b ===

=== ITEM id=4b070c0ded82f0bf ===
Gold sentences and facts:
Sentence 0: The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering music and culture in city neighborhoods and city government.
  Fact 0.0: The television industry developed in New York.
  Fact 0.1: The television industry is a significant employer in New York City's economy.
  Fact 0.2: The three major American broadcast networks ABC, CBS and NBC are all headquartered in New York.
  Fact 0.3: Many cable networks are based in New York City.
  Fact 0.4: Cable networks based in New York City include MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central.
  Fact 0.5: The City of New York operates a public broadcast service, NYCTV.
  Fact 0.6: NYCTV has produced several original Emmy Award-winning shows covering music and culture in city neighborhoods and city government.
Sentence 1: Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers. The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere on February 7, 2018 and conclude on February 25, 2018.
  Fact 1.0: Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin-off series of the American reality television series Big Brother.
  Fact 1.1: The Celebrity Big Brother season will air during the winter of the 2017–18 network television season on CBS.
  Fact 1.2: The Celebrity Big Brother season will be the second U.S. Big Brother season to air outside the usual summer television season.
  Fact 1.3: The first U.S. Big Brother season to air outside the usual summer television season was Big Brother 9 in 2008.
  Fact 1.4: Julie Chen will return as host of Celebrity Big Brother.
  Fact 1.5: Allison Grodner and Rich Meehan will return as executive producers of Celebrity Big Brother.
  Fact 1.6: Celebrity Big Brother will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America.
  Fact 1.7: CBS announced that Celebrity Big Brother is set to premiere on February 7, 2018.
  Fact 1.8: CBS announced that Celebrity Big Brother is set to conclude on February 25, 2018.
Sentence 2: "The Chisholms" is akin to the unsuccessful 1977 NBC venture, "The Oregon Trail". In that series, Rod Taylor's character of Evan Thorpe, a widowed father, leaves Illinois in 1842 to seek a new life for his three children in Oregon.
  Fact 2.0: "The Chisholms" is akin to the unsuccessful 1977 NBC venture "The Oregon Trail".
  Fact 2.1: In "The Oregon Trail", Rod Taylor's character Evan Thorpe, a widowed father, leaves Illinois in 1842.
  Fact 2.2: In "The Oregon Trail", Evan Thorpe seeks a new life for his three children in Oregon.

Retrieved items:
<item 1>
Big Brother (American TV series)
The series currently has two spin - offs: Big Brother: Over The Top, which was the first reality game show to air exclusively on a streaming platform airing in
Fall 2016 on CBS's streaming service, CBS All Access; and Celebrity Big Brother, set to air on CBS in early 2018.
</item 1>

<item 2>
CBC Television
With the closure of E! and other changes in the media landscape, several former CBC affiliates have since joined City or Global, or closed altogether.
</item 2>

<item 3>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 3>

<item 4>
The Breakfast Club (radio show)
The Breakfast Club is an American syndicated radio show based in New York City hosted by DJ Envy, Angela Yee and Charlamagne tha God. It currently airs in 50
plus markets around the country and on REVOLT every morning. Common topics of discussion on the show are celebrity gossip (especially in the hip hop industry),
progressive politics, sexual and dating issues.
</item 4>

<item 5>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 5>

<item 6>
Celebrity Big Brother (American TV series)
The main television coverage of Celebrity Big Brother was screened on CBS during the winter of the 2017 -- 18 network television season. CBS decided to schedule
the spin - off during the February 2018 sweeps period to counterprogram NBC's coverage of the 2018 Winter Olympics. Episodes aired on Sundays, Mondays,
Wednesdays, and Fridays with two special episodes on Thursday, February 8 and Saturday, February 24. All episodes aired for one hour and aired from 8: 00 - 9:
00 p.m. EST; the Friday episodes and the season finale, however, ran for two hours each (from 8: 00 - 10: 00 p.m. EST). The live Internet feeds returned for the
American version of Celebrity Big Brother as part of CBS All Access. Alongside the weekly shows on CBS, the companion series Big Brother: After Dark returned on
Pop under the title Celebrity Big Brother: After Dark. The show provided live coverage nightly from inside the House.
</item 6>

<item 7>
Chris Bury
Christopher Robert "Chris" Bury (born December 10, 1953) is an American journalist at Al Jazeera America, where he is a correspondent for America Tonight. He is
best known for being a correspondent at ABC News "Nightline", where he also served as substitute anchor. Bury was also a national correspondent based in Chicago
for "World News with Diane Sawyer" and "Good Morning America".
</item 7>

<item 8>
New York City
The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all
headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network,
AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering
music and culture in city neighborhoods and city government.
</item 8>

<item 9>
Chris Harrison
Christopher Bryan Harrison (born July 26, 1971) is an American television and game show host, best known for his role as host of the ABC reality television
dating show, The Bachelor since 2002, and its spin - offs The Bachelorette since 2003, Bachelor Pad from 2010 to 2012, Bachelor in Paradise since 2014, the
first season of Bachelor in Paradise: After Paradise in 2015, Bachelor Live in 2016, and The Bachelor Winter Games in 2018. He has also served as the host of
the syndicated version of Who Wants to Be a Millionaire? since 2015.
</item 9>

<item 10>
Bigg Boss
Bigg Boss is a Hindi (Bollywood) adaption of Big Brother created in Netherlands by John de Mol Jr., largely based on the Celebrity Big Brother model owned by
the Endemol Shine Group. The show was named Bigg Boss and a house was constructed for the purpose of the show at Lonavla in Maharashtra. Bigg Boss debuted on
television in 2006 through Sony Entertainment Television with Arshad Warsi as the host. The show gained popularity after Shilpa Shetty emerged as the winner in
Celebrity Big Brother 5 (UK) and replaced Warsi as the host in the second season of Bigg Boss. From the second season, the show has moved to Viacom 18's Colors.
</item 10>
=== END ITEM id=4b070c0ded82f0bf ===
