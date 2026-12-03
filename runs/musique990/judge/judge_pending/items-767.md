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

=== ITEM id=c3304f0cb9d219b5 ===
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
Pleasant Hill, Nevada County, Arkansas
Pleasant Hill is an unincorporated community in Nevada County, Arkansas, United States. Pleasant Hill is located on Arkansas Highway 19, north-northwest of
Prescott.
</item 1>

<item 2>
Death Note: Light Up the New World
Death Note: Light Up the New World (デスノート Light up the NEW world, Desu Nōto Light up the NEW world) is a 2016 Japanese detective supernatural psychological
horror thriller film directed by Shinsuke Sato. The film is based on the manga series Death Note written by Tsugumi Ohba and illustrated by Takeshi Obata and is
a sequel to Death Note 2: The Last Name (2006), but thematically takes place after the Death Note: New Generation mini series. It premiered in Japan on October
29, 2016, by Warner Bros.
</item 2>

<item 3>
Guillotine
Laquiante, an officer of the Strasbourg criminal court, designed a beheading machine and employed Tobias Schmidt, a German engineer and harpsichord maker, to
construct a prototype. Antoine Louis is also credited with the design of the prototype. The memoirs of the official executioner claim that King Louis XVI (an
amateur locksmith) recommended that an oblique blade be used instead of a crescent blade, lest the blade not fit all necks (ironically, the king's own was
offered up discreetly as an example). The first execution by guillotine was performed on highwayman Nicolas Jacques Pelletier on 25 April 1792. He was executed
in front of what is now the city hall of Paris (Place de l'hôtel de ville). All citizens deemed guilty of a crime punishable by death were from then on executed
there, until the scaffold was moved on 21 August to the Place du Carrousel.
</item 3>

<item 4>
Yabakei
The gorge of is a nationally designated Place of Scenic Beauty spanning the municipalities of Kusu and Nakatsu in Ōita Prefecture, Japan. Located within
Yaba-Hita-Hikosan Quasi-National Park, it was selected as one of the 100 Landscapes of Japan during the Shōwa era.
</item 4>

<item 5>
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
</item 5>

<item 6>
Not Too Young To Run
The bill was first read at Nigeria's House of Representatives and was passed with votes of (86 - 10) in Senate on July 26, 2017 and 261 - 23 in House of
Representatives on July 27, 2017. The bill passed first and second reading in Nigeria's Parliament and was presented to Committee on Constitutional Review. For
any constitutional amendments to become a law in Nigeria, the amendments needed to be presented to all the House of Assemblies of 36 states of federation and
not less than 24 states are expected to vote Yes to the amendments. It was reported by 33 house of assemblies in Nigeria voted Yes, except Zamfara, Lagos and
Kano. The bill was rejected by Taraba State of Assembly initially, but, was reversed after the group made a press release inaugurating the Taraba House of
Assembly into the Hall of Shame. On February 16, 2018, the conveners gave the Nigeria Parliaments and their president 30days ultimatum to conclude the processes
of passage and signing of the bill into law.
</item 6>

<item 7>
Arnold Schwarzenegger
Schwarzenegger became a naturalized U.S. citizen on September 17, 1983. Shortly before he gained his citizenship, he asked the Austrian authorities for the
right to keep his Austrian citizenship, as Austria does not usually allow dual citizenship. His request was granted, and he retained his Austrian citizenship.
In 2005, Peter Pilz, a member of the Austrian Parliament from the Austrian Green Party, demanded that Parliament revoke Schwarzenegger's Austrian citizenship
due to his decision not to prevent the executions of Donald Beardslee and Stanley Williams, causing damage of reputation to Austria, where the death penalty has
been abolished since 1968. This demand was based on Article 33 of the Austrian Citizenship Act that states: "A citizen, who is in the public service of a
foreign country, shall be deprived of his citizenship, if he heavily damages the reputation or the interests of the Austrian Republic." Pilz claimed that
Schwarzenegger's actions in support of the death penalty (prohibited in Austria under Protocol 13 of the European Convention on Human Rights) had indeed done
damage to Austria's reputation.
</item 7>

<item 8>
Capital punishment in the United States
Several states have never had capital punishment, the first being Michigan, which abolished it shortly after entering the Union. (However, the United States
government executed Tony Chebatoris at the Federal Correctional Institution in Milan, Michigan in 1938.) Article 4, Section 46 of Michigan's fourth Constitution
(ratified in 1963; effective in 1964) prohibits any law providing for the penalty of death. Attempts to change the provision have failed. In 2004, a
constitutional amendment proposed to allow capital punishment in some circumstances failed to make it on the November ballot after a resolution failed in the
legislature and a public initiative failed to gather enough signatures.
</item 8>

<item 9>
Springfield, Illinois
Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a
state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The
designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
</item 9>

<item 10>
Old Sparky
It was the sole means of execution in Florida from 1924 until 2000, when the Florida State Legislature, under pressure from the U.S. Supreme Court, signed
lethal injection into law. Although no one has been executed in this manner since 1999, prisoners awaiting execution on Florida's death row may still be
electrocuted at their request. It is currently located in Florida State Prison on the outskirts of Starke. It was notorious for frequent malfunctions in the
1990s, namely in the cases of Jesse Tafero (executed May 4, 1990), Pedro Medina (executed March 25, 1997) and Allen Lee Davis (executed July 8, 1999).
Reportedly, six - inch flames shot out of Tafero's head and 12 - inch flames shot out of Medina's head, raising the question whether use of the electric chair
was cruel and unusual punishment. After the Medina execution, Florida Attorney General Bob Butterworth commented, ``People who wish to commit murder, they'd
better not do it in the state of Florida because we may have a problem with the electric chair. ''
</item 10>

<item 11>
Kassel
Kassel (; spelled Cassel until 1928) is a city located on the Fulda River in northern Hesse, Germany. It is the administrative seat of the Regierungsbezirk
Kassel and the district of the same name and had 200,507 inhabitants in December 2015. The former capital of the state of Hesse-Kassel has many palaces and
parks, including the Bergpark Wilhelmshöhe, which is a UNESCO World Heritage Site. Kassel is also known for the "documenta" exhibitions of contemporary art.
Kassel has a public university with 25,000 students (2018) and a multicultural population (39% of the citizens in 2017 had a migration background).
</item 11>

<item 12>
Samurai
Emperor Meiji abolished the samurai's right to be the only armed force in favor of a more modern, western-style, conscripted army in 1873. Samurai became
Shizoku (士族) who retained some of their salaries, but the right to wear a katana in public was eventually abolished along with the right to execute commoners
who paid them disrespect. The samurai finally came to an end after hundreds of years of enjoyment of their status, their powers, and their ability to shape the
government of Japan. However, the rule of the state by the military class was not yet over. In defining how a modern Japan should be, members of the Meiji
government decided to follow the footsteps of the United Kingdom and Germany, basing the country on the concept of noblesse oblige. Samurai were not a political
force under the new order. With the Meiji reforms in the late 19th century, the samurai class was abolished, and a western-style national army was established.
The Imperial Japanese Armies were conscripted, but many samurai volunteered as soldiers, and many advanced to be trained as officers.
</item 12>

<item 13>
Death Note (2017 film)
Nat Wolff as Light Turner / ``Kira '': A high - school student who discovers the titular`` Death Note'' and uses it to kill criminals by writing their names and
causes of death, and thus, alongside Mia Sutton, becoming the world - famous serial killer known as ``Kira '', while praised by law enforcement.
</item 13>

<item 14>
Robert Khayat
Robert Conrad "Bob" Khayat (born April 18, 1938) was the 15th Chancellor of the University of Mississippi. He was appointed in 1995. Khayat, a former student of
the University of Mississippi, is the only Chancellor of the university to be a member of the Student Hall of Fame there. He has B.A. and J.D. degrees from the
University of Mississippi and a LL.M. degree from Yale University.
</item 14>

<item 15>
Punishment of the Sons of Corah
The Punishment of the Sons of Corah or Punishment of the Rebels is a fresco by the Italian Renaissance painter Sandro Botticelli, executed in 1480–1482 in the
Sistine Chapel, Rome.
</item 15>

<item 16>
Mizugaki
Mizugaki is a climbing area in Japan, located in the northern part of the Yamanashi Prefecture. The forest of Mizugaki is owned by the Emperor of Japan.
</item 16>

<item 17>
Caucasus Governorate
Caucasus Governorate (, "Kavkazskaya guberniya") was an administrative division (a "guberniya") of the Russian Empire, which existed from 1802 until 1822. Its
seat was located in Georgiyevsk. The governorate was located in the south of the European part of the Russian Empire. In 1822, the governorate was abolished and
transformed into Caucasus Oblast, with the administrative center in Stavropol.
</item 17>

<item 18>
Rita Mayfield
Rita Mayfield is a member of the Illinois House of Representatives who has represented the 60th district since July 2010 after her appointment to complete the
term of State Representative Eddie Washington who died of a heart attack the month before.
</item 18>

<item 19>
Heresy
Within six years of the official criminalization of heresy by the Emperor, the first Christian heretic to be executed, Priscillian, was condemned in 386 by
Roman secular officials for sorcery, and put to death with four or five followers. However, his accusers were excommunicated both by Ambrose of Milan and Pope
Siricius, who opposed Priscillian's heresy, but "believed capital punishment to be inappropriate at best and usually unequivocally evil". For some years after
the Reformation, Protestant churches were also known to execute those they considered heretics, including Catholics. The last known heretic executed by sentence
of the Roman Catholic Church was Spanish schoolmaster Cayetano Ripoll in 1826. The number of people executed as heretics under the authority of the various
"ecclesiastical authorities"[note 1] is not known.[note 2] One of the first examples of the word as translated from the Nag Hammadi's Apocalypse of Peter was"
they will cleave to the name of a dead man thinking that they will become pure.
</item 19>

<item 20>
Capital punishment in the United States
Capital punishment is a legal penalty in the United States, currently used by 31 states and the federal government. Its existence can be traced to the beginning
of the American colonies. The United States is the only Western country currently applying the death penalty, one of 57 countries worldwide applying it, and was
the first to develop lethal injection as a method of execution, which has since been adopted by five other countries.
</item 20>

<item 21>
Capital punishment in California
On July 16, 2014, federal judge Cormac J. Carney of the United States District Court ruled that California's death penalty system is unconstitutional because it
is arbitrary and plagued with delay. The state has not executed a prisoner since 2006. The judge stated that the current system violates the Eighth Amendment's
ban on cruel and unusual punishment by imposing a sentence that ``no rational jury or legislature could ever impose: life in prison, with the remote possibility
of death. ''
</item 21>

<item 22>
Kazakhstan at the Olympics
Kazakhstan first participated at the Olympic Games as an independent nation in 1994, and has sent athletes to compete in every Games since then. Prior to the
dissolution of the Soviet Union, Kazakh athletes competed as part of the Soviet Union at the Olympics, and were also part of the Unified Team in 1992.
</item 22>

<item 23>
Capital punishment in Oregon
In 1984, Measure 6 amended the state constitution to once more make the death penalty legal. Measure 7, a statutory measure passed in the same year, required a
separate sentencing hearing before a jury in cases of aggravated murder.
</item 23>

<item 24>
Meiji (era)
The Meiji government assured the foreign powers that it would follow the old treaties negotiated by the bakufu and announced that it would act in accordance
with international law. Mutsuhito, who was to reign until 1912, selected a new reign title—Meiji, or Enlightened Rule—to mark the beginning of a new era in
Japanese history. To further dramatize the new order, the capital was relocated from Kyoto, where it had been situated since 794, to Tokyo (Eastern Capital),
the new name for Edo. In a move critical for the consolidation of the new regime, most daimyōs voluntarily surrendered their land and census records to the
Emperor in the abolition of the Han system, symbolizing that the land and people were under the Emperor's jurisdiction.
</item 24>

<item 25>
Kortelisy
Kortelisy is a village in Ukraine which was destroyed on September 23, 1942 by Germany during the Nazi invasion of the Soviet Union during World War II. Almost
the entire population of 2,892 people were killed.
</item 25>

<item 26>
Frank Kubatzki
Frank Kubatzki (May 12, 1877 – ?) was an American blacksmith from Milwaukee who served three terms as a Democratic member of the Wisconsin State Assembly
representing the 8th Milwaukee County District (8th Ward of the City of Milwaukee).
</item 26>

<item 27>
Reynolds v. United States
Reynolds v. United States, 98 U.S. 145 (1878), was a Supreme Court of the United States case that held that religious duty was not a defense to a criminal
indictment. "Reynolds" was the first Supreme Court opinion to address the First Amendment's protection of religious liberties, impartial juries and the
Confrontation Clauses of the Sixth Amendment.
</item 27>

<item 28>
United States v. Seale
United States v. Seale is a federal criminal case in the United States, in which Ku Klux Klan member James Ford Seale was prosecuted and convicted for his role
in the racially motivated murders in 1964 of two black teens.
</item 28>

<item 29>
Olga Kuragina
She competed for the USSR in the 1980 Summer Olympics held in Moscow, in the Pentathlon where she won the bronze medal behind team mates Nadezhda Tkachenko and
Olga Rukavishnikova for a Soviet clean sweep in the last Olympic pentathlon competition, after 1980 the women competed in the heptathlon event instead.
</item 29>

<item 30>
Nanjing
Both the Qing viceroy and the Taiping king resided in buildings that would later be known as the Presidential Palace. When Qing forces led by Zeng Guofan retook
the city in 1864, a massive slaughter occurred in the city with over 100,000 estimated to have committed suicide or fought to the death. Since the Taiping
Rebellion began, Qing forces allowed no rebels speaking its dialect to surrender. This policy of mass murder of civilians occurred in Nanjing.
</item 30>

<item 31>
Capital punishment in the United States
Puerto Rico's constitution expressly forbids capital punishment, stating "The death penalty shall not exist", setting it apart from all U.S. states and
territories other than Michigan, which also has a constitutional prohibition (eleven other states and the District of Columbia have abolished capital punishment
through statutory law). However, capital punishment is still applicable to offenses committed in Puerto Rico, if they fall under the jurisdiction of the federal
government, though federal death penalty prosecutions there have generated significant controversy.
</item 31>

<item 32>
Kōkoku
Kōkoku (興国) was a Japanese era of the Southern Court during the Era of Northern and Southern Courts after Engen and before Shōhei, lasting from April 1340 to
December 1346. The emperor in Kyoto was . Go-Kōgon's Southern Court rival in Yoshino during this time-frame was .
</item 32>

<item 33>
Capital punishment in the United States
Capital punishment is a legal penalty in the United States, currently used by 31 states, the federal government, and the military. Its existence can be traced
to the beginning of the American colonies. The United States is the only Western country currently applying the death penalty, one of 54 countries worldwide
applying it, and was the first to develop lethal injection as a method of execution, which has since been adopted by five other countries.
</item 33>

<item 34>
Central Prison
Central Prison is a prison operated by the North Carolina Department of Correction (NCDOC) in Raleigh, North Carolina. The prison, west of Downtown Raleigh, is
on of land and is bounded by a double wire fence with a razor ribbon on top. NCDOC describes the original building as "castle-like."
</item 34>

<item 35>
Kremlin Senate
The Kremlin Senate () is a building within the grounds of the Moscow Kremlin in Russia. Initially constructed from 1776 to 1787, it originally housed the Moscow
branch of the Governing Senate, the highest judiciary and legislative office of Imperial Russia. Currently, it houses the Russian presidential administration
and is a highly secured and restricted area closed to the public. At present, only the southern corner façade, opposite the Tsar Cannon can be viewed.
</item 35>

<item 36>
What Remains of Edith Finch
The Finches are an American family living on the coast of Washington state. Dubbed ``America's most unfortunate family, ''the Finches believe they are being
pursued by a curse; every member of the family, going back at least five generations, has died an untimely death, and only one child from each generation has
survived to have children of their own.
</item 36>

<item 37>
Sino-Tibetan relations during the Ming dynasty
Despite this glowing message by the Emperor, Chan writes that a year later in 1446, the Ming court cut off all relations with the Karmapa hierarchs. Until then,
the court was unaware that Deshin Shekpa had died in 1415. The Ming court had believed that the representatives of the Karma Kagyu who continued to visit the
Ming capital were sent by the Karmapa.
</item 37>

<item 38>
Capital punishment in the United States
As of November 2008, there is only one person on death row facing capital punishment who has not been convicted of murder. Demarcus Sears remains under a death
sentence in Georgia for the crime of "kidnapping with bodily injury." Sears was convicted in 1986 for the kidnapping and bodily injury of victim Gloria Ann
Wilbur. Wilbur was kidnapped and beaten in Georgia, raped in Tennessee, and murdered in Kentucky. Sears was never charged with the murder of Wilbur in Kentucky,
but was sentenced to death by a jury in Georgia for "kidnapping with bodily injury."
</item 38>

<item 39>
Russian Soviet Federative Socialist Republic
On April 17, 1946, the Kaliningrad Oblast — the northern portion of the former German province of East Prussia—was annexed by the Soviet Union and made part of
the Russian SFSR.
</item 39>

<item 40>
Capital punishment in Illinois
Democratic Governor Pat Quinn signed legislation on March 9, 2011 to abolish the death penalty in Illinois to go into effect July 1, 2011, and commuted the
death sentences of the fifteen inmates on Illinois' death row to life imprisonment. Quinn was criticized for signing the bill after saying that he supported the
death penalty during the 2010 gubernatorial campaign after which he defeated the Republican candidate with 50.4% of the vote.
</item 40>

<item 41>
Thomas Trantino
Thomas Trantino (born February 11, 1938) is an American convicted murderer who was sentenced to life in prison for the execution style shooting deaths in 1963
of two police officers in Lodi, New Jersey. He was sentenced to death by electrocution, which was commuted to life in prison after the death penalty was
abolished in the 1970s. This began a long battle for parole, which continued until his release from prison in 2002.
</item 41>

<item 42>
Hanged, drawn and quartered
Although the Act of Parliament defining high treason remains on the United Kingdom's statute books, during a long period of 19th - century legal reform the
sentence of hanging, drawing, and quartering was changed to drawing, hanging until dead, and posthumous beheading and quartering, before being abolished in
England in 1870. The death penalty for treason was abolished in 1998.
</item 42>

<item 43>
Washington State Prison
Washington State Prison is located in Davisboro in Washington County, Georgia. It is a facility for a maximum of 1548 adult male inmates at minimum and medium
security. It is a part of the Georgia Department of Corrections.
</item 43>

<item 44>
Kanije Eyalet
The province of Kanije was established in 1600 after the town of Kanije was captured from Habsburgs. This newly conquered area was joined with territory of
Zigetvar Province, which was formed in 1596 from some sanjaks of Budin Province (which had been expanded as a result of the Ottoman territorial gains during the
Long War) and Bosnia Province. The Kanije Eyalet existed until the capture of Kanije by Habsburg Monarchy in 1690. It was formally ceded to Habsburg Monarchy by
the Treaty of Karlowitz in 1699.
</item 44>

<item 45>
Bone Thugs-n-Harmony
Due to conflicts within the group, longtime members Krayzie Bone and Wish Bone officially left the group in April 2011 to work with their independent label, The
Life Entertainment. They would later return, officially re-unifying the group. In August 2013, however, Layzie Bone announced that he would be stepping aside to
work more on his solo career. In the same month, BTNH signed with eOne Entertainment (formerly known as Koch Records), who they had previously partnered with to
release 2006's Thug Stories. Layzie Bone has since re-united with the group. On April 28th the entire group performed a show in Biloxi, MS along with Juvenile &
Nelly. On June 1st of 2018, Bone Thugs will be reuniting for a show just outside Boston, Massachusetts, at the Wonderland Ballroom in Revere, MA.
</item 45>

<item 46>
Chitti Gatti
Chitti Gatti is a hamlet located in Gandhian (village) of Inayatabad union council, of Mansehra area, of Hazara, Khyber-Pakhtunkhwa, Pakistan. Since early
times, it is especially notable for two Hindu festivals which occur on 6th Phagan and on 1st Baisakh, as mentioned by an early Settlement Report;, dedicated to
the worship of the deity Shiva. The present old Shiva Temple here on this site, which has been recently restored, was originally constructed by a Raja of Jammu
in the 1830s as an act of devotion. According to the latest archaeological research, there were probably earlier Hindu temples on this same site, but the
ancient "Shiva Lingam" (or "Ling") inside the temple's precincts is truly ancient and at least 2000 years old. The temple and "Lingam" still attract many Hindu
pilgrims and tourists each year, especially at the time of the annual "Maha Shivratri' festival.
</item 46>

<item 47>
Nepeuskun, Wisconsin
Nepeuskun, sometimes called Nepeuskin is a town in Winnebago County, Wisconsin, United States. The population was 710 at the 2010 census. The unincorporated
communities of Koro and Rush Lake are located in the town.
</item 47>

<item 48>
Cao (state)
Later on, the States of Cao and Song became hostile towards each other. Duke Jing of Song captured Duke Dao of Cao in 515 BC and held him prisoner until his
death. Thereafter, disorder broke out in Cao and Duke Dao's successors Duke Sheng of Cao and Duke Yin of Cao were killed one after another. Duke Fei of Cao
became ruler and betrayed the State of Jin by invading the State of Song. As a result, Duke Jing of Song attacked Cao. No troops from the State of Jin came to
the rescue such that the State of Cao was exterminated in 487 BC after the capture of Duke Fei of Cao.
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
Nagasaki
On August 9, 1945 the population was estimated to be 263,000. As of 1 March 2017, the city had population of 425,723 and a population density of 1,000 persons
per km2.
</item 50>

<item 51>
Holcomb, Washington
Holcomb is a small unincorporated community on Highway 6 in Pacific County, Washington, United States, about 6 miles southeast of Raymond. It was founded as a
stop on the Northern Pacific Railroad line and named after a company official.
</item 51>

<item 52>
Abolition of Corporal Punishment Act, 1997
The Abolition of Corporal Punishment Act, 1997 (Act No. 33 of 1997) is an act of the Parliament of South Africa that abolished judicial corporal punishment. It
followed the Constitutional Court's 1995 decision in the case of S v Williams and Others that caning of juveniles was unconstitutional. Although the ruling in S
v Williams was limited to the corporal punishment of males under the age of 21, Justice Langa mentioned in dicta that there was a consensus that corporal
punishment of adults was also unconstitutional.
</item 52>

<item 53>
Capital punishment in the United States
The method of execution of federal prisoners for offenses under the Violent Crime Control and Law Enforcement Act of 1994 is that of the state in which the
conviction took place. If the state has no death penalty, the judge must choose a state with the death penalty for carrying out the execution. For offenses
under the Drug Kingpin Act of 1988, the method of execution is lethal injection. The Federal Correctional Complex in Terre Haute, Indiana is currently the home
of the only death chamber for federal death penalty recipients in the United States, where inmates are put to death by lethal injection. The complex has so far
been the only location used for federal executions post-Gregg. Timothy McVeigh and Juan Garza were put to death in June 2001, and Louis Jones, Jr. was put to
death on March 18, 2003.
</item 53>

<item 54>
La Cantuta massacre
The La Cantuta massacre, in which supposed members of Sendero Luminoso, a university professor and nine students from Lima's La Cantuta University were abducted
by a military death squad, took place in Peru on 18 July 1992 during the presidency of Alberto Fujimori. The incident occurred two days after the Shining Path's
Tarata bombing left over 40 dead in Lima Province.
</item 54>

<item 55>
2011 Al Hillah bombing
The 2011 Al Hillah bombing was an attack that took place in the city of Hillah on the 5 May 2011. A suicide bomber detonated a car full of explosives at a local
police station, killing 24 recruits and injuring at least 72 more. A few days after the explosion the Islamic State of Iraq claimed responsibility for it,
saying it was revenge for the death of Osama Bin Laden on 2 May 2011. The insurgents apparently scouted the police HQ for some time before attacking during peak
hours when more than 200 people were inside the building.
</item 55>

<item 56>
Samurai
Following the Battle of Hakusukinoe against Tang China and Silla in 663 AD that led to a Japanese retreat from Korean affairs, Japan underwent widespread
reform. One of the most important was that of the Taika Reform, issued by Prince Naka no Ōe (Emperor Tenji) in 646 AD. This edict allowed the Japanese
aristocracy to adopt the Tang dynasty political structure, bureaucracy, culture, religion, and philosophy. As part of the Taihō Code, of 702 AD, and the later
Yōrō Code, the population was required to report regularly for census, a precursor for national conscription. With an understanding of how the population was
distributed, Emperor Mommu introduced a law whereby 1 in 3–4 adult males was drafted into the national military. These soldiers were required to supply their
own weapons, and in return were exempted from duties and taxes. This was one of the first attempts by the Imperial government to form an organized army modeled
after the Chinese system. It was called "Gundan-Sei" (軍団制) by later historians and is believed to have been short-lived.[citation needed]
</item 56>

<item 57>
Capital punishment in the United States
The death penalty is sought and applied more often in some jurisdictions, not only between states but within states. A 2004 Cornell University study showed that
while 2.5 percent of murderers convicted nationwide were sentenced to the death penalty, in Nevada 6 percent were given the death penalty. Texas gave 2 percent
of murderers a death sentence, less than the national average. Texas, however, executed 40 percent of those sentenced, which was about four times higher than
the national average. California had executed only 1 percent of those sentenced.
</item 57>

<item 58>
Krasnyi Mak
Krasny Mak (; ; ) is a selo in Bakhchysarai Raion of the Autonomous Republic of Crimea, a territory recognized by a majority of countries as part of Ukraine and
incorporated by Russia as the Republic of Crimea. It is located in the Crimean Mountains, southerly of Bakhchysarai. The village stretches along the Bystryanka
creek, a tributary of the river Belbek. Population:
</item 58>

<item 59>
Capital punishment in the United States
Other capital crimes include: the use of a weapon of mass destruction resulting in death, espionage, terrorism, certain violations of the Geneva Conventions
that result in the death of one or more persons, and treason at the federal level; aggravated rape in Louisiana, Florida, and Oklahoma; extortionate kidnapping
in Oklahoma; aggravated kidnapping in Georgia, Idaho, Kentucky and South Carolina; aircraft hijacking in Alabama and Mississippi; assault by an escaping capital
felon in Colorado; armed robbery in Georgia; drug trafficking resulting in a person's death in Florida; train wrecking which leads to a person's death, and
perjury which leads to a person's death in California, Colorado, Idaho and Nebraska.
</item 59>

<item 60>
Capital punishment in New Zealand
Capital punishment in New Zealand first appeared in a codified form when it became a British territory in 1840, and was first employed in 1842. It was last used
in 1957, abolished for murder in 1961, and abolished altogether, including for treason, in 1989. During the period that it was in effect, 85 people were
executed.
</item 60>

<item 61>
Heian period
Following Kammu's death in 806 and a succession struggle among his sons, two new offices were established in an effort to adjust the Taika-Taihō administrative
structure. Through the new Emperor's Private Office, the emperor could issue administrative edicts more directly and with more self-assurance than before. The
new Metropolitan Police Board replaced the largely ceremonial imperial guard units. While these two offices strengthened the emperor's position temporarily,
soon they and other Chinese-style structures were bypassed in the developing state. In 838 the end of the imperial-sanctioned missions to Tang China, which had
begun in 630, marked the effective end of Chinese influence. Tang China was in a state of decline, and Chinese Buddhists were severely persecuted, undermining
Japanese respect for Chinese institutions. Japan began to turn inward.
</item 61>

<item 62>
Execution of Louis XVI
The execution of Louis XVI, by means of the guillotine, a major event of the French Revolution, took place on 21 January 1793 at the Place de la Révolution
(``Revolution Square '', formerly Place Louis XV, and renamed Place de la Concorde in 1795) in Paris. The National Convention had convicted the king (17 January
1792) in a near - unanimous vote (while no one voted`` not guilty'', several deputies abstained) and condemned him to death by a simple majority.
</item 62>

<item 63>
Tanzania
Countrywide, sued by California Attorney General Jerry Brown for "unfair business practices" and "false advertising" was making high cost mortgages "to
homeowners with weak credit, adjustable rate mortgages (ARMs) that allowed homeowners to make interest-only payments". When housing prices decreased, homeowners
in ARMs then had little incentive to pay their monthly payments, since their home equity had disappeared. This caused Countrywide's financial condition to
deteriorate, ultimately resulting in a decision by the Office of Thrift Supervision to seize the lender.
</item 63>

<item 64>
Fort Washita
Fort Washita is the former United States military post and National Historic Landmark located in Durant, Oklahoma on SH 199. Established in 1842 by General
(later President) Zachary Taylor to protect citizens of the Choctaw and Chickasaw Nations from the Plains Indians it was later abandoned by Federal forces at
the beginning of the American Civil War. Confederate troops held the post until the end of the war when they burned the remaining structures. It was never
reoccupied by the United States military. After years in private hands the Oklahoma Historical Society bought the fort grounds in 1962 and restored the site.
Today the Fort Washita Historic Site and Museum is a tourist attraction and hosts several events throughout the year.
</item 64>

<item 65>
School corporal punishment
In state - run schools, and in private schools where at least part of the funding came from government, corporal punishment was outlawed by the British
Parliament in 1986, following a 1982 ruling by the European Court of Human Rights that such punishment could not be administered without parental consent, and
that a child's ``right to education ''could not be infringed by suspending children who, with parental approval, refused to submit to corporal punishment. In
other private schools, it was banned in 1998 (England and Wales), 2000 (Scotland) and 2003 (Northern Ireland). Schools had to keep a record of punishments
inflicted, and there are occasional press reports of examples of these`` punishment books'' having survived.
</item 65>

<item 66>
Whiskeytown, California
Whiskeytown is an unincorporated community in Shasta County, California, United States. The ZIP Code is 96095. The community is inside area code 530. Although
once a bustling mining town, there are very few people living in Whiskeytown as of today. The entire town of Whiskeytown was flooded to make way for Whiskeytown
Lake in 1962. The ZIP Code of 96095 is now defunct as it has been taken over by ZIP Code 96033 in nearby French Gulch. The town of Whiskeytown is now properly
part of French Gulch as the original post office and store (that were moved to higher ground in 1962) closed after 40 years. But Whiskeytown appears on many
maps. All that remains is the relocated store, a few residences, mostly occupied by National Recreation Area personnel, and old mines that are above the water
level of the lake. Whiskeytown is registered as a California Historical Landmark.
</item 66>

<item 67>
Ronald Ryan
Ronald Joseph Ryan (21 February 1925 -- 3 February 1967) was the last person to be legally executed in Australia. Ryan was found guilty of shooting and killing
warder George Hodson during an escape from Pentridge Prison, Victoria, in 1965. Ryan's hanging was met with some of the largest public protests in the history
of Australia and led to the end of capital punishment. The death penalty was abolished in 1985.
</item 67>

<item 68>
Swastika, Ontario
Swastika ( or ) is a small community founded around a mining site in Northern Ontario, Canada in 1908. Today it is within the municipal boundaries of Kirkland
Lake, Ontario. It has frequently been noted on lists of unusual place names.
</item 68>

<item 69>
East Prussia
After the expulsion of the German population ethnic Russians, Belarusians, and Ukrainians were settled in the northern part. In the Soviet part of the region, a
policy of eliminating all remnants of German history was pursued. All German place names were replaced by new Russian names. The exclave was a military zone,
which was closed to foreigners; Soviet citizens could only enter with special permission. In 1967 the remnants of Königsberg Castle were demolished on the
orders of Leonid Brezhnev to make way for a new "House of the Soviets".
</item 69>

<item 70>
Tennessee
Capital punishment has existed in Tennessee at various times since statehood. Before 1913 the method of execution was hanging. From 1913 to 1915 there was a
hiatus on executions but they were reinstated in 1916 when electrocution became the new method. From 1972 to 1978, after the Supreme Court ruled (Furman v.
Georgia) capital punishment unconstitutional, there were no further executions. Capital punishment was restarted in 1978, although those prisoners awaiting
execution between 1960 and 1978 had their sentences mostly commuted to life in prison. From 1916 to 1960 the state executed 125 inmates. For a variety of
reasons there were no further executions until 2000. Since 2000, Tennessee has executed six prisoners and has 73 prisoners on death row (as of April 2015).
</item 70>

<item 71>
Capital punishment in the United States
Only around 6 percent of death sentences are overturned on state collateral review. In 2010, the death sentences of 53 inmates were overturned as a result of
legal appeals or high court reversals.
</item 71>

<item 72>
Kremlin, Wisconsin
Kremlin is an unincorporated community located in the town of Pembine, Marinette County, Wisconsin, United States. Kremlin is located on the Canadian National
Railway southeast of Niagara.
</item 72>

<item 73>
Uzbekistan
Following 11 September 2001 terrorist attacks in the U.S., Uzbekistan approved the U.S. Central Command's request for access to an air base, the Karshi-Khanabad
airfield, in southern Uzbekistan. However, Uzbekistan demanded that the U.S. withdraw from the airbases after the Andijan massacre and the U.S. reaction to this
massacre. The last US troops left Uzbekistan in November 2005.
</item 73>

<item 74>
Capital punishment in the United States
Previous post-Furman mass clemencies took place in 1986 in New Mexico, when Governor Toney Anaya commuted all death sentences because of his personal opposition
to the death penalty. In 1991, outgoing Ohio Governor Dick Celeste commuted the sentences of eight prisoners, among them all four women on the state's death
row. And during his two terms (1979–1987) as Florida's Governor, Bob Graham, although a strong death penalty supporter who had overseen the first post-Furman
involuntary execution as well as 15 others, agreed to commute the sentences of six people on the grounds of "possible innocence" or "disproportionality."
</item 74>

<item 75>
Dissolution of the Soviet Union
On September 30, 1989, thousands of Belorussians, denouncing local leaders, marched through Minsk to demand additional cleanup of the 1986 Chernobyl disaster
site in Ukraine. Up to 15,000 protesters wearing armbands bearing radioactivity symbols and carrying the banned red-and-white Belorussian national flag filed
through torrential rain in defiance of a ban by local authorities. Later, they gathered in the city center near the government's headquarters, where speakers
demanded resignation of Yefrem Sokolov, the republic's Communist Party leader, and called for the evacuation of half a million people from the contaminated
zones.
</item 75>

<item 76>
Ran Zhi
Ran Zhi, as Ran Min's oldest son, was created crown prince when he proclaimed the new state in 350 after overthrowing the Later Zhao emperor Shi Jian and
declared himself emperor. He created Ran Zhi's mother Lady Dong empress. After he was captured and executed by Former Yan's prince Murong Jun in 352, Empress
Dong tried to hold out but was eventually forced to surrender. Murong Jun created her the Lady Fengxi and created Ran Zhi the Marquess of Haibin. In 354, the
Former Yan official Song Bin (宋斌) was accused of leading a plot to have Ran Zhi made emperor, and it was said that all who were involved were executed —
implying, but not explicitly stating, that Ran Zhi was executed as well. A number of officials named Ran during the later Northern Wei Dynasty claimed descent
from Ran Min, presumably through Ran Zhi.
</item 76>

<item 77>
Pulaski High School
Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and
Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
</item 77>

<item 78>
Dan Reitz
Dan Reitz (born 1954) is a former Democratic member of the Illinois House of Representatives, representing the 116th District from his July 23, 1997 appointment
until he stepped down in May 2011. Jerry Costello II was appointed to serve the remainder of Reitz's term.
</item 78>

<item 79>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 79>

<item 80>
Capital punishment in the United States
Congress acted defiantly toward the Supreme Court by passing the Drug Kingpin Act of 1988 and the Federal Death Penalty Act of 1994 that made roughly fifty
crimes punishable by death, including crimes that do not always involve the death of someone. Such non-death capital offenses include treason, espionage (spying
for another country), and high-level drug trafficking. Since no one has yet been sentenced to death for such non-death capital offenses, the Supreme Court has
not ruled on their constitutionality.
</item 80>

<item 81>
Bart Magunda Katureebe
Bart Magunda Katureebe is a Ugandan judge and the Chief Justice of Uganda. He was appointed to that position on 5 March 2015. Before that, he was a justice of
the Supreme Court of Uganda.
</item 81>

<item 82>
Guinea-Bissau
On the evening of 12 April 2012, members of the country's military staged a coup d'état and arrested the interim president and a leading presidential candidate.
Former vice chief of staff, General Mamadu Ture Kuruma, assumed control of the country in the transitional period and started negotiations with opposition
parties.
</item 82>

<item 83>
Capital punishment in the United States
Other states with long histories of no death penalty include Wisconsin (the only state with only one execution), Rhode Island (although later reintroduced, it
was unused and abolished again), Maine, North Dakota, Minnesota, West Virginia, Iowa, and Vermont. The District of Columbia has also abolished the death
penalty; it was last used in 1957. Oregon abolished the death penalty through an overwhelming majority in a 1964 public referendum but reinstated it in a 1984
joint death penalty/life imprisonment referendum by an even higher margin after a similar 1978 referendum succeeded but was not implemented due to judicial
rulings.
</item 83>

<item 84>
Camp Defiance
The new camp, named Camp Defiance, was established December 17. Camp Defiance was located on the south side of Mine Creek and just barely inside the Kansas
border.
</item 84>

<item 85>
Azerbaijan People's Government
This militia started a bloodless coup on November 18, 1945 and by November 21, 1945 they had captured all remaining government posts in the province, and
Iranian Azerbaijan "became an autonomous republic under the direction of a 39-member national executive committee".  The reality of the power seems to have been
exercised by Mohammed Biriya, the Minister of Propaganda and head of the local secret police.At the same time, the US was steadily increasing its military
assistance to the Iranian government. Under pressure by the Western powers, the Soviet Union revoked its support of the newly created state and the Iranian
military succeeded in re-establishing Iranian rule in November 1946. According to Tadeusz Swietochowski:
</item 85>

<item 86>
Ko Sung-kuk
During his career as an instructor for the Political Science Department at Korea University, the authorities sentenced Ko Sung-kuk to 3 years of imprisonment,
and to a 3-year suspension of teaching license under the National Security Act on November 27, 1986.
</item 86>

<item 87>
Karnataka State Human Rights Commission
The Karnataka State Human Rights Commission was formally constituted by the Government order No. LAW 20 LAG 05 dated 28 June 2005. However, the present
chairperson and members were appointed by the Governor of Karnataka vide notification No. LAW 17 HRC 2005 Dt. 23.07. 2007 & 28.07. 2007
</item 87>

<item 88>
States of Nigeria
The Federal Capital Territory was established in 1991. In 1987 two new states were established, followed by another nine in 1991, bringing the total to 30. The
latest change, in 1996, resulted in the present number of 36 states.
</item 88>

<item 89>
Heresy
In some modern day nations and regions in which Sharia law is ostensibly practiced, heresy remains an offense punishable by death. One example is the 1989 fatwa
issued by the government of Iran, offering a substantial bounty for anyone who succeeds in the assassination of author Salman Rushdie, whose writings were
declared as heretical.
</item 89>

<item 90>
Kashinka Hollow
Kashinka Hollow is a tributary of East Branch Briar Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through
Briar Creek Township. Its watershed has an area of . The median pH of the stream is 7.565. It has the lowest visual assessment score of any stream in the Briar
Creek watershed. The stream's watershed lies over limestone, shale, siltstone, and mudstone.
</item 90>

<item 91>
Nigeria
The new head of state, Ibrahim Babangida, declared himself president and commander in chief of the armed forces and the ruling Supreme Military Council. He set
1990 as the official deadline for a return to democratic governance. Babangida's tenure was marked by a flurry of political activity: he instituted the
International Monetary Fund's Structural Adjustment Program (SAP) to aid in the repayment of the country's crushing international debt, which most federal
revenue was dedicated to servicing. He enrolled Nigeria in the Organisation of the Islamic Conference, which aggravated religious tensions in the country.
</item 91>

<item 92>
Kirtley, Kentucky
Kirtley is an unincorporated community in Ohio County, Kentucky, United States. Kirtley is located near the Green River in western Ohio County, west-northwest
of Centertown.
</item 92>

<item 93>
Warren Hill (murderer)
Warren Hill (June 1960 – January 27, 2015) was a prisoner executed in Georgia in the United States. Hill was originally sentenced to life imprisonment for
shooting and killing his girlfriend, Myra Wright, in 1985. He was subsequently sentenced to death for killing his cellmate, Joseph Handspike. In 1990 Hill
killed Handspike in their cell by bludgeoning him to death with a wooden board studded with nails.
</item 93>

<item 94>
Nikita Belykh
Nikita Belykh was born on June 13, 1975. He graduated from Perm State University. In 1998 he became vice president of the Perm Financial-Industrial Group. In
2001 Belykh was first elected to the Legislative Assembly of the Perm Oblast, where he became chairman of the committee on economic policy and taxation.
</item 94>

<item 95>
Szlachta
About that time the "executionist movement" (Polish: "egzekucja praw"--"execution of the laws") began to take form. Its members would seek to curb the power of
the magnates at the Sejm and to strengthen the power of king and country. In 1562 at the Sejm in Piotrków they would force the magnates to return many leased
crown lands to the king, and the king to create a standing army (wojsko kwarciane). One of the most famous members of this movement was Jan Zamoyski. After his
death in 1605, the movement lost its political force.
</item 95>

<item 96>
Capital punishment in the United States
Within the context of the overall murder rate, the death penalty cannot be said to be widely or routinely used in the United States; in recent years the average
has been about one execution for about every 700 murders committed, or 1 execution for about every 325 murder convictions. However, 32 of the 50 states still
execute people. Among them, Alabama has the highest per capita rate of death sentences. This is due to judges overriding life imprisonment sentences and
imposing the death penalty. No other states allow this.
</item 96>

<item 97>
Dissolution of the Soviet Union
In mid-November The Shevchenko Ukrainian Language Society was officially registered. On November 19, 1989, a public gathering in Kiev attracted thousands of
mourners, friends and family to the reburial in Ukraine of three inmates of the infamous Gulag Camp No. 36 in Perm in the Ural Mountains: human-rights activists
Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn. Their remains were reinterred in Baikove Cemetery. On November 26, 1989, a day of prayer and fasting was proclaimed
by Cardinal Myroslav Lubachivsky, thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II
and Soviet President Gorbachev. On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic
congregations to register as legal organizations. The decree was proclaimed on December 1, coinciding with a meeting at the Vatican between the pope and the
Soviet president.
</item 97>

<item 98>
Trial of Daniel Dean
The Daniel Dean Trial of Scott County, Virginia was a trial that took place in the town of Estiville (Gate City), Virginia in July 1877. What makes this trial
unique is that it was the first and only time that an individual was convicted of murder in the state of Virginia based solely on circumstantial evidence.
</item 98>

<item 99>
Furman v. Georgia
In the following four years, 37 states enacted new death penalty laws aimed at overcoming the court's concerns about arbitrary imposition of the death penalty.
Several statutes that mandated bifurcated trials, with separate guilt - innocence and sentencing phases, and imposing standards to guide the discretion of
juries and judges in imposing capital sentences, were upheld in a series of Supreme Court decisions in 1976, led by Gregg v. Georgia. Other statutes enacted in
response to Furman, such as Louisiana's which mandated imposition of the death penalty upon conviction of a certain crime, were struck down in cases of that
same year.
</item 99>

<item 100>
Capital punishment in Ireland
Capital punishment in the Republic of Ireland was abolished in statute law in 1990, having been abolished in 1964 for most offences including ordinary murder.
The last to be executed was Michael Manning, hanged for murder in 1954. All subsequent death sentences, the last handed down in 1985, were commuted by the
President, on the advice of the Government, to terms of imprisonment of up to 40 years. The Twenty - first Amendment of the constitution, passed by referendum
in 2001, prohibits the reintroduction of the death penalty, even during a state of emergency or war. Capital punishment is also forbidden by several human
rights treaties to which the state is a party.
</item 100>
=== END ITEM id=c3304f0cb9d219b5 ===
