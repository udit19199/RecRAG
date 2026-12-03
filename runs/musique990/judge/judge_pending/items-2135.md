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

=== ITEM id=a75e90f56a565e40 ===
Gold sentences and facts:
Sentence 0: "Grievous Bodily Harm" grossed $82,267 at the box office in Australia. However it did sell to American company Fries Entertainment for over $1 million.
  Fact 0.0: Grievous Bodily Harm grossed $82,267 at the box office in Australia.
  Fact 0.1: Grievous Bodily Harm did sell to the American company Fries Entertainment.
  Fact 0.2: Grievous Bodily Harm sold to Fries Entertainment for over $1 million.
Sentence 1: The Things They Carried (1990) is a collection of linked short stories by American novelist Tim O'Brien, about a platoon of American soldiers fighting on the ground in the Vietnam War. His third book about the war, it is based upon his experiences as a soldier in the 23rd Infantry Division.
  Fact 1.0: The Things They Carried (1990) is a collection of linked short stories by American novelist Tim O'Brien.
  Fact 1.1: The Things They Carried is about a platoon of American soldiers fighting on the ground in the Vietnam War.
  Fact 1.2: The Things They Carried is the third book by Tim O'Brien about the war.
  Fact 1.3: The Things They Carried is based upon Tim O'Brien's experiences as a soldier in the 23rd Infantry Division.
Sentence 2: In 1964 compulsory National Service for 20 - year - old males was introduced under the National Service Act (1964). The selection of conscripts was made by a sortition or lottery draw based on date of birth, and conscripts were obligated to give two years' continuous full - time service, followed by a further three years on the active reserve list. The full - time service requirement was reduced to eighteen months in October 1971.
  Fact 2.0: In 1964 compulsory National Service for 20-year-old males was introduced under the National Service Act (1964).
  Fact 2.1: Conscripts were selected by a sortition or lottery draw based on date of birth.
  Fact 2.2: Conscripts were obligated to give two years' continuous full-time service.
  Fact 2.3: Conscripts were obligated to serve a further three years on the active reserve list after full-time service.
  Fact 2.4: The full-time service requirement was reduced to eighteen months in October 1971.

Retrieved items:
<item 1>
Tears of the Sun
Willis produced "Tears of the Sun" through Cheyenne Enterprises, his production company, and took the title from an early sub–title for "Live Free or Die Hard",
the fourth film in the "Die Hard" series. He filmed the sequel on the condition that he could use its sub-title for his SEALs war film. The cast of "Tears of
the Sun" includes actual African refugees living in the United States.
</item 1>

<item 2>
Saving Private Ryan
An elderly veteran visits the Normandy American Cemetery and Memorial with his family. Upon seeing one particular grave, he falls to his knees overcome with
emotion. The scene then shifts to the morning of June 6, 1944, as American soldiers land on Omaha Beach as part of the Normandy Invasion. They suffer heavy
losses in assaulting German defensive positions of artillery and machine guns raining down intense fire on the American forces. Captain John H. Miller of the
2nd Ranger Battalion assembles a group to penetrate the German defenses, leading to a breakout from the beach. Elsewhere on the beach, a dead soldier lies face
- down in the bloody surf; his pack is stenciled Ryan, S.
</item 2>

<item 3>
Guilty of Treason
Guilty of Treason is a 1950 American drama film directed by Felix E. Feist and starring Charles Bickford, Bonita Granville and Paul Kelly. Also known by the
alternative title Treason, it is an anti-communist and anti-Soviet film about the story of József Mindszenty, a Roman Catholic cardinal from Hungary. Mindszenty
spoke out against the Nazi occupation of his country during World War II, as well as the later Communist regime. Because of his opposition to the Soviet regime,
Mindszenty was arrested and tortured. After his release, he took refuge in the US Embassy in Budapest for many years, maintaining his support for the Hungarians
who wanted an end to the Russian occupation.
</item 3>

<item 4>
Canadian Armed Forces
At the end of the Second World War, Canada possessed the fourth-largest air force and fifth-largest naval surface fleet in the world, as well as the largest
volunteer army ever fielded. Conscription for overseas service was introduced only near the end of the war, and only 2,400 conscripts actually made it into
battle. Originally, Canada was thought to have had the third-largest navy in the world, but with the fall of the Soviet Union, new data based on Japanese and
Soviet sources found that to be incorrect.
</item 4>

<item 5>
Grievous Bodily Harm
"Grievous Bodily Harm" grossed $82,267 at the box office in Australia. However it did sell to American company Fries Entertainment for over $1 million.
</item 5>

<item 6>
Death Mills
Death Mills (or Die Todesmühlen) is a 1945 American film directed by Billy Wilder and produced by the United States Department of War. The film was intended for
German audiences to educate them about the atrocities committed by the Nazi regime. For the German version, "Die Todesmühlen", Hanus Burger is credited as the
writer and director, while Wilder supervised the editing. Wilder is credited with directing the English-language version.
</item 6>

<item 7>
Military history of the United States during World War II
The military history of the United States in World War II covers the war against Germany, Italy, Japan and starting with the 7 December 1941 attack on Pearl
Harbor. During the first two years of World War II, the United States had maintained formal neutrality as made officially in the Quarantine Speech delivered by
U.S. President Franklin D. Roosevelt in 1937, while supplying Britain, the Soviet Union, and China with war material through the Lend - Lease Act which was
signed into law on 11 March 1941, as well as deploying the U.S. military to replace the British invasion forces in Iceland. In the Pacific Theater, there was
unofficial early U.S. combat activity such as the Flying Tigers. The U.S. economic sanctions on Japan, as part of the effort to deter Japanese military
aggression in Asia and the Pacific, was a major cause of the Japanese attack on Pearl Harbor.
</item 7>

<item 8>
Military history of the United States
The Persian Gulf War was a conflict between Iraq and a coalition force of 34 nations led by the United States. The lead up to the war began with the Iraqi
invasion of Kuwait in August 1990 which was met with immediate economic sanctions by the United Nations against Iraq. The coalition commenced hostilities in
January 1991, resulting in a decisive victory for the U.S. led coalition forces, which drove Iraqi forces out of Kuwait with minimal coalition deaths. Despite
the low death toll, over 180,000 US veterans would later be classified as "permanently disabled" according to the US Department of Veterans Affairs (see Gulf
War Syndrome). The main battles were aerial and ground combat within Iraq, Kuwait and bordering areas of Saudi Arabia. Land combat did not expand outside of the
immediate Iraq/Kuwait/Saudi border region, although the coalition bombed cities and strategic targets across Iraq, and Iraq fired missiles on Israeli and Saudi
cities.
</item 8>

<item 9>
Korean War
On 23 September 1946, an 8,000-strong railroad worker strike began in Pusan. Civil disorder spread throughout the country in what became known as the Autumn
uprising. On 1 October 1946, Korean police killed three students in the Daegu Uprising; protesters counter-attacked, killing 38 policemen. On 3 October, some
10,000 people attacked the Yeongcheon police station, killing three policemen and injuring some 40 more; elsewhere, some 20 landlords and pro-Japanese South
Korean officials were killed. The USAMGIK declared martial law.
</item 9>

<item 10>
Conscription in Australia
In 1964 compulsory National Service for 20 - year - old males was introduced under the National Service Act (1964). The selection of conscripts was made by a
sortition or lottery draw based on date of birth, and conscripts were obligated to give two years' continuous full - time service, followed by a further three
years on the active reserve list. The full - time service requirement was reduced to eighteen months in October 1971.
</item 10>

<item 11>
Saving Private Ryan
In the present day, an elderly veteran visits the Normandy American Cemetery and Memorial with his family. Upon seeing one particular grave, he falls to his
knees overcome with emotion. The scene then shifts to the morning of June 6, 1944, as American soldiers land on Omaha Beach as part of the Normandy Invasion.
They suffer heavy losses in assaulting German positions defended by artillery and machine guns. Captain John H. Miller of the 2nd Ranger Battalion assembles a
group to penetrate the German defenses, leading to a breakout from the beach. Elsewhere on the beach, a dead soldier is face down in the bloody surf; his pack
is stenciled Ryan, S.
</item 11>

<item 12>
Military history of the United States during World War II
On 11 December 1941, Adolf Hitler and Nazi Germany declared war against the United States, the same day that the United States declared war on Germany and
Italy.
</item 12>

<item 13>
The Things They Carried
The Things They Carried (1990) is a collection of linked short stories by American novelist Tim O'Brien, about a platoon of American soldiers fighting on the
ground in the Vietnam War. His third book about the war, it is based upon his experiences as a soldier in the 23rd Infantry Division.
</item 13>

<item 14>
Military history of the United States during World War II
Following the attack on Pearl Harbor, President Roosevelt officially pronounced 7 December 1941, as ``a date which will live in infamy ''and asked for a
declaration of war on Japan before a joint session of Congress on 8 December 1941. The motion passed with only one vote against it, in both chambers. Just three
days later, on 11 December 1941 Adolf Hitler declared war on the United States, and had already remarked on the evening of the date of the Japanese attack
that`` We ca n't lose the war at all. We now have an ally which has never been conquered in 3,000 years''.
</item 14>

<item 15>
United States declaration of war upon Germany (1941)
December 11, 1941, the United States Congress declared war upon Germany (Pub. L. 77 -- 331, Sess. 1, ch. 564, 55 Stat. 796), hours after Germany declared war on
the United States after the Japanese attack on Pearl Harbor. The vote was 88 -- 0 in the Senate and 393 -- 0 in the House.
</item 15>

<item 16>
Australia in the Korean War
The Liberal government of Australia, led by Prime Minister Robert Menzies, immediately responded to the UN resolution by offering military assistance. 17,000
Australians served in the Korean War between 1950 and 1953, and they suffered 339 dead, and 1200 wounded.
</item 16>

<item 17>
Gone with the Wind (film)
Gone with the Wind Theatrical pre-release poster Directed by Victor Fleming Produced by David O. Selznick Screenplay by Sidney Howard Based on Gone with the
Wind by Margaret Mitchell Starring Clark Gable Vivien Leigh Leslie Howard Olivia de Havilland Music by Max Steiner Cinematography Ernest Haller Edited by Hal C.
Kern James E. Newcom Production companies Selznick International Pictures Metro - Goldwyn - Mayer Distributed by Loew's Inc. Release date December 15, 1939
(1939 - 12 - 15) (Atlanta premiere) Running time 221 minutes 234 -- 238 minutes (with overture, intermission, entr'acte, and exit music) Country United States
Language English Budget $3.85 million Box office > $390 million
</item 17>

<item 18>
The Handmaid's Tale
The Handmaid's Tale is set in the Republic of Gilead, a theonomic military dictatorship formed within the borders of what was formerly the United States of
America.
</item 18>

<item 19>
Born in the U.S.A. (song)
``Born in the U.S.A. ''is a 1984 song written and performed by Bruce Springsteen, and released on the album of the same name. One of Springsteen's best - known
singles, Rolling Stone ranked the song 275th on their list of`` The 500 Greatest Songs of All Time'', and in 2001, the RIAA's Songs of the Century placed the
song 59th (out of 365). The song addresses the harmful effects of the Vietnam War on Americans and the treatment of Vietnam veterans upon their return home. It
is an ironic retort to the indifference and hostility with which Vietnam veterans were met.
</item 19>

<item 20>
United States Army
The United States joined World War II in December 1941 after the Japanese attack on Pearl Harbor. On the European front, U.S. Army troops formed a significant
portion of the forces that captured North Africa and Sicily, and later fought in Italy. On D-Day, June 6, 1944, and in the subsequent liberation of Europe and
defeat of Nazi Germany, millions of U.S. Army troops played a central role. In the Pacific War, U.S. Army soldiers participated alongside the United States
Marine Corps in capturing the Pacific Islands from Japanese control. Following the Axis surrenders in May (Germany) and August (Japan) of 1945, army troops were
deployed to Japan and Germany to occupy the two defeated nations. Two years after World War II, the Army Air Forces separated from the army to become the United
States Air Force in September 1947 after decades of attempting to separate. Also, in 1948, the army was desegregated by order of President Harry S. Truman.
</item 20>
=== END ITEM id=a75e90f56a565e40 ===

=== ITEM id=74ec75e7ee0cf783 ===
Gold sentences and facts:
Sentence 0: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy, imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning. New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government. By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
  Fact 0.0: Charlemagne's court in Aachen was the centre of the cultural revival sometimes called the "Carolingian Renaissance".
  Fact 0.1: Literacy increased during the Carolingian Renaissance.
  Fact 0.2: Development in the arts, architecture and jurisprudence increased during the Carolingian Renaissance.
  Fact 0.3: Liturgical and scriptural studies developed during the Carolingian Renaissance.
  Fact 0.4: The English monk Alcuin (d. 804) was invited to Aachen.
  Fact 0.5: Alcuin brought the education available in the monasteries of Northumbria to Aachen.
  Fact 0.6: Charlemagne's chancery used a new script known today as Carolingian minuscule.
  Fact 0.7: Carolingian minuscule allowed a common writing style that advanced communication across much of Europe.
  Fact 0.8: Charlemagne sponsored changes in church liturgy.
  Fact 0.9: Charlemagne imposed the Roman form of church service on his domains.
  Fact 0.10: Charlemagne imposed the Gregorian chant in liturgical music for the churches.
  Fact 0.11: An important activity for scholars in this period was the copying, correcting, and dissemination of basic works on religious and secular topics.
  Fact 0.12: This copying, correcting, and dissemination aimed at encouraging learning.
  Fact 0.13: New works on religious topics were produced in this period.
  Fact 0.14: Schoolbooks were also produced in this period.
  Fact 0.15: Grammarians of the period modified the Latin language.
  Fact 0.16: They changed Latin from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government.
  Fact 0.17: By the reign of Charlemagne, the language had diverged so much from Classical Latin that it was later called Medieval Latin.
Sentence 1: Charlemagne (/ ˈʃɑːrləmeɪn /) or Charles the Great (2 April 742 -- 28 January 814), numbered Charles I, was King of the Franks from 768, King of the Lombards from 774 and Holy Roman Emperor from 800. He united much of Europe during the early Middle Ages. He was the first recognised emperor in western Europe since the fall of the Western Roman Empire three centuries earlier. The expanded Frankish state that Charlemagne founded is called the Carolingian Empire.
  Fact 1.0: Charlemagne, also called Charles the Great, lived from 2 April 742 to 28 January 814.
  Fact 1.1: Charlemagne was numbered Charles I.
  Fact 1.2: Charlemagne was King of the Franks from 768.
  Fact 1.3: Charlemagne was King of the Lombards from 774.
  Fact 1.4: Charlemagne was Holy Roman Emperor from 800.
  Fact 1.5: Charlemagne united much of Europe during the early Middle Ages.
  Fact 1.6: Charlemagne was the first recognised emperor in western Europe since the fall of the Western Roman Empire three centuries earlier.
  Fact 1.7: The expanded Frankish state that Charlemagne founded is called the Carolingian Empire.
Sentence 2: Sylvester is a name derived from the Latin adjective silvestris meaning ``wooded ''or`` wild'', which derives from the noun silva meaning ``woodland ''. Classical Latin spells this with i. In Classical Latin y represented a separate sound distinct from i, not a native Latin sound but one used in transcriptions of foreign words. After the Classical period y came to be pronounced as i. Spellings with Sylv - in place of Silv - date from after the Classical period.
  Fact 2.0: Sylvester is a name derived from the Latin adjective silvestris.
  Fact 2.1: The Latin adjective silvestris means "wooded" or "wild".
  Fact 2.2: Silvestris derives from the noun silva meaning "woodland".
  Fact 2.3: Classical Latin spells Sylvester with i.
  Fact 2.4: In Classical Latin, y represented a separate sound distinct from i.
  Fact 2.5: The Classical Latin y sound was not a native Latin sound but was used in transcriptions of foreign words.
  Fact 2.6: After the Classical period, y came to be pronounced as i.
  Fact 2.7: Spellings with Sylv- in place of Silv- date from after the Classical period.

Retrieved items:
<item 1>
Julia Livilla
Julia Livilla was the youngest great-granddaughter of Emperor Augustus, great-niece and adoptive granddaughter of the Emperor Tiberius, sister of the Emperor
Caligula, niece of the Emperor Claudius, and through her eldest sister Agrippina the Younger, maternal aunt of the Emperor Nero. In most ancient literary
sources, on inscriptions and on coins, she is simply called "Julia". It is possible that she dropped the use of her cognomen after the "damnatio memoriae" of
her paternal aunt Livilla (sister of Germanicus and Claudius) after whom she was named. However, on her sepulchral inscription, she is explicitly named
"Livilla, daughter of Germanicus", which suggests that in her time she was called either "Julia" or "Livilla".
</item 1>

<item 2>
History of Rome
At the peak of Roman imperial power in the 2nd century, the population of the city numbered about a million people, a size that it never attained again until
its becoming the capital of the Republic of Italy in 1946; close to three percent of the population of the empire lived within its limits. Following the Crisis
of the Third Century and the transfer of the imperial capital to Constantinople in AD 330, Rome entered a period of gradual decline.
</item 2>

<item 3>
Greeks
Greek surnames were widely in use by the 9th century supplanting the ancient tradition of using the father’s name, however Greek surnames are most commonly
patronymics. Commonly, Greek male surnames end in -s, which is the common ending for Greek masculine proper nouns in the nominative case. Exceptionally, some
end in -ou, indicating the genitive case of this proper noun for patronymic reasons. Although surnames in mainland Greece are static today, dynamic and changing
patronymic usage survives in middle names where the genitive of father's first name is commonly the middle name (this usage having been passed on to the
Russians). In Cyprus, by contrast, surnames follow the ancient tradition of being given according to the father’s name. Finally, in addition to Greek-derived
surnames many have Latin, Turkish and Italian origin.
</item 3>

<item 4>
State church of the Roman Empire
Nicene Christianity became the state church of the Roman Empire with the Edict of Thessalonica in 380 AD, when Emperor Theodosius I made it the Empire's sole
authorized religion. The Eastern Orthodox Church, Oriental Orthodoxy, and the Catholic Church each claim to be the historical continuation of this church in its
original form, but do not identify with it in the caesaropapist form that it took later. Unlike Constantine I, who with the Edict of Milan of 313 AD had
established tolerance for Christianity without placing it above other religions and whose involvement in matters of the Christian faith extended to convoking
councils of bishops who were to determine doctrine and to presiding at their meetings, but not to determining doctrine himself, Theodosius established a single
Christian doctrine (specified as that professed by Pope Damasus I of Rome and Pope Peter II of Alexandria) as the Empire's official religion.
</item 4>

<item 5>
Charlemagne
Charlemagne (/ ˈʃɑːrləmeɪn /) or Charles the Great (2 April 742 -- 28 January 814), numbered Charles I, was King of the Franks from 768, King of the Lombards
from 774, and Holy Roman Emperor from 800. He united much of western and central Europe during the early Middle Ages. He was the first recognized emperor to
rule from western Europe since the fall of the Western Roman Empire three centuries earlier. The expanded Frankish state that Charlemagne founded is called the
Carolingian Empire. He was later invalidly canonized by the antipope Paschal III.
</item 5>

<item 6>
Gallic Empire
The Gallic Empire () or the Gallic Roman Empire are names used in modern historiography for a breakaway part of the Roman Empire that functioned "de facto" as a
separate state from 260 to 274. It originated during the Crisis of the Third Century, when a series of Roman military leaders and aristocrats declared
themselves emperors and took control of Gaul and adjacent provinces without attempting to conquer Italy or otherwise seize the central Roman administrative
apparatus.
</item 6>

<item 7>
Religion in ancient Rome
In 295, a certain Maximilian refused military service; in 298 Marcellus renounced his military oath. Both were executed for treason; both were Christians. At
some time around 302, a report of ominous haruspicy in Diocletian's domus and a subsequent (but undated) dictat of placatory sacrifice by the entire military
triggered a series of edicts against Christianity. The first (303 AD) "ordered the destruction of church buildings and Christian texts, forbade services to be
held, degraded ofﬁcials who were Christians, re-enslaved imperial freedmen who were Christians, and reduced the legal rights of all Christians... [Physical] or
capital punishments were not imposed on them" but soon after, several Christians suspected of attempted arson in the palace were executed. The second edict
threatened Christian priests with imprisonment and the third offered them freedom if they performed sacrifice. An edict of 304 enjoined universal sacrifice to
traditional gods, in terms that recall the Decian edict.
</item 7>

<item 8>
Roman (given name)
Roman is a male first name. It has distant origins dating back to the Roman Empire and the Latin language. It comes from the Latin word ``romanus '', which
means`` of Rome''. In this initial sense, the title ``Roman ''means`` a citizen of the Roman Empire'', a man of Roman (or Byzantine) culture, Latin or Greek.
The name day festival for Roman may take place on different days depending on the country.
</item 8>

<item 9>
Middle Ages
As Western Europe witnessed the formation of new kingdoms, the Eastern Roman Empire remained intact and experienced an economic revival that lasted into the
early 7th century. There were fewer invasions of the eastern section of the empire; most occurred in the Balkans. Peace with Persia, the traditional enemy of
Rome, lasted throughout most of the 5th century. The Eastern Empire was marked by closer relations between the political state and Christian Church, with
doctrinal matters assuming an importance in eastern politics that they did not have in Western Europe. Legal developments included the codification of Roman
law; the first effort—the Theodosian Code—was completed in 438. Under Emperor Justinian (r. 527–565), another compilation took place—the Corpus Juris Civilis.
Justinian also oversaw the construction of the Hagia Sophia in Constantinople and the reconquest of North Africa from the Vandals and Italy from the Ostrogoths,
under Belisarius (d. 565). The conquest of Italy was not complete, as a deadly outbreak of plague in 542 led to the rest of Justinian's reign concentrating on
defensive measures rather than further conquests.
</item 9>

<item 10>
Friedrich Christian, Margrave of Meissen
Albert Leopold Friedrich Christian Sylvester Anno Macarius, Prince of Saxony, Duke of Saxony, Margrave of Meissen (31 December 1893 – 9 August 1968) was the
second son of Frederick Augustus III, the last reigning king of Saxony before the abolition of the monarchy in 1918. Upon his father's death in 1932, he became
the head of the Royal House of Saxony. He was Captain à la suite in the Royal Bulgarian Infantry, and Grand Master of the Order of the Rue Crown, and also a
Knight in the Order of the Black Eagle and Knight Grand Cross in the Sovereign Military Order of Malta. As head of the House of Wettin after 1932, he styled
himself as "Friedrich Christian, Margrave of Meissen".
</item 10>

<item 11>
Julia the Younger
Julia the Younger was not a member of the Julian gens by birth: being the daughter of Marcus Vipsanius Agrippa made her a "Vipsania Agrippina" by birth,
although there are no contemporary sources that show that that name was ever used for her. She came to belong to the household of the Julio-Claudian dynasty as
she was raised and instructed by her maternal grandfather Augustus. Further, Augustus adopted Tiberius as his son (and heir), while Tiberius was remarried to
Julia the Elder. Augustus became something of a "paternal" grandfather to Julia the Elder's children, too, including Julia the Younger. A "formal" adoption "in
the family of the Caesars" among the offspring of Agrippa and Julia the Elder is however only recorded regarding Vipsania Julia's brothers Gaius Vipsanius
Agrippa—hence Gaius Julius Caesar—and Lucius Vipsanius Agrippa—hence Lucius Julius Caesar.
</item 11>

<item 12>
Gallia Belgica
Provincia Belgica Province of the Roman Empire 22 BC -- 5th century Capital Durocortorum (modern Reims) Augusta Treverorum (modern Trier) Historical era
Antiquity Established after the Gallic Wars 22 BC Ended with Frankish Kingdoms 5th century Today part of Belgium France Luxembourg Germany < 90 Netherlands < 90
</item 12>

<item 13>
Sylvester
Sylvester is a name derived from the Latin adjective silvestris meaning ``wooded ''or`` wild'', which derives from the noun silva meaning ``woodland ''.
Classical Latin spells this with i. In Classical Latin y represented a separate sound distinct from i, not a native Latin sound but one used in transcriptions
of foreign words. After the Classical period y came to be pronounced as i. Spellings with Sylv - in place of Silv - date from after the Classical period.
</item 13>

<item 14>
Alboin
However, the "Prosopography of the Later Roman Empire" interprets events and sources differently, believing that Alboin married Chlothsind when already a king
in or shortly before 561, the year of Chlothar's death.
</item 14>

<item 15>
Tiberius Coruncanius
Tiberius Coruncanius (died 241 BC) was a consul of the Roman Republic in 280 BC. As a military commander in that year and the following, he was known for the
battles against Pyrrhus of Epirus that led to the expression "Pyrrhic victory". He was the first plebeian Pontifex Maximus, and possibly the first teacher of
Roman law to offer public instruction.
</item 15>

<item 16>
Julius Caesar's invasions of Britain
In the course of his Gallic Wars, Julius Caesar invaded Britain twice: in 55 and 54 BC. The first invasion, in late summer, was unsuccessful, gaining the Romans
little else besides a beachhead on the coast of Kent. The second invasion achieved more: the Romans installed a king, Mandubracius, who was friendly to Rome,
and they forced the submission of Mandubracius's rival, Cassivellaunus. No territory was conquered and held for Rome; instead, all Roman - occupied territory
was restored to the allied Trinovantes, along with the promised tribute of the other tribes in what is now eastern England.
</item 16>

<item 17>
Middle Ages
The coronation of Charlemagne as emperor on Christmas Day 800 is regarded as a turning point in medieval history, marking a return of the Western Roman Empire,
since the new emperor ruled over much of the area previously controlled by the western emperors. It also marks a change in Charlemagne's relationship with the
Byzantine Empire, as the assumption of the imperial title by the Carolingians asserted their equivalence to the Byzantine state. There were several differences
between the newly established Carolingian Empire and both the older Western Roman Empire and the concurrent Byzantine Empire. The Frankish lands were rural in
character, with only a few small cities. Most of the people were peasants settled on small farms. Little trade existed and much of that was with the British
Isles and Scandinavia, in contrast to the older Roman Empire with its trading networks centred on the Mediterranean. The empire was administered by an itinerant
court that travelled with the emperor, as well as approximately 300 imperial officials called counts, who administered the counties the empire had been divided
into. Clergy and local bishops served as officials, as well as the imperial officials called missi dominici, who served as roving inspectors and
troubleshooters.
</item 17>

<item 18>
Middle Ages
Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did
development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen
and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as
Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy,
imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for
scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning.
New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of
the Roman Empire into a more flexible form to fit the needs of the church and government.
</item 18>

<item 19>
Roman Republic
The Hortensian Law deprived the patricians of their last weapon against the plebeians, and thus resolved the last great political question of the era. No such
important political changes occurred between 287 BC and 133 BC. The important laws of this era were still enacted by the senate. In effect, the plebeians were
satisfied with the possession of power, but did not care to use it. The senate was supreme during this era because the era was dominated by questions of foreign
and military policy. This was the most militarily active era of the Roman Republic.
</item 19>

<item 20>
Palermo
As the Roman Empire was falling apart, Palermo fell under the control of several Germanic tribes. The first were the Vandals in 440 AD under the rule of their
king Geiseric. The Vandals had occupied all the Roman provinces in North Africa by 455 establishing themselves as a significant force. They acquired Corsica,
Sardinia and Sicily shortly afterwards. However, they soon lost these newly acquired possessions to the Ostrogoths. The Ostrogothic conquest under Theodoric the
Great began in 488; Theodoric supported Roman culture and government unlike the Germanic Goths. The Gothic War took place between the Ostrogoths and the Eastern
Roman Empire, also known as the Byzantine Empire. Sicily was the first part of Italy to be taken under control of General Belisarius who was commissioned by
Eastern Emperor. Justinian I solidified his rule in the following years.
</item 20>

<item 21>
History of Germany
The concept of Germany as a distinct region in central Europe can be traced to Roman commander Julius Caesar, who referred to the unconquered area east of the
Rhine as Germania, thus distinguishing it from Gaul (France), which he had conquered. The victory of the Germanic tribes in the Battle of the Teutoburg Forest
(AD 9) prevented annexation by the Roman Empire, although the Roman provinces of Germania Superior and Germania Inferior were established along the Rhine.
Following the Fall of the Western Roman Empire, the Franks conquered the other West Germanic tribes. When the Frankish Empire was divided among Charlemagne's
heirs in 843, the eastern part became East Francia. In 962, Otto I became the first emperor of the Holy Roman Empire, the medieval German state.
</item 21>

<item 22>
Holy Roman Empire
In 768 Pepin's son Charlemagne became King of the Franks and began an extensive expansion of the realm. He eventually incorporated the territories of present -
day France, Germany, northern Italy, and beyond, linking the Frankish kingdom with Papal lands. On Christmas Day of 800, Pope Leo III crowned Charlemagne
emperor, restoring the title in the West for the first time in over three centuries.
</item 22>

<item 23>
Somerset
The people of Somerset are mentioned in the Anglo-Saxon Chronicle's entry for AD 845, in the inflected form "Sumursætum", and the county is recorded in the
entry for 1015 using the same name. The archaic name Somersetshire was mentioned in the Chronicle's entry for 878. Although "Somersetshire" was in common use as
an alternative name for the county, it went out of fashion in the late 19th century, and is no longer used possibly due to the adoption of "Somerset" as the
county's official name after the establishment of the county council in 1889. As with other counties not ending in "shire," the suffix was superfluous, as there
was no need to differentiate between the county and a town within it.
</item 23>

<item 24>
History of Rome
After 650 BC, the Etruscans became dominant in Italy and expanded into north - central Italy. Roman tradition claimed that Rome had been under the control of
seven kings from 753 to 509 BC beginning with the mythical Romulus who was said to have founded the city of Rome along with his brother Remus. The last three
kings were said to be Etruscan (at least partially) -- namely Tarquinius Priscus, Servius Tullius and Tarquinius Superbus. (Priscus is said by the ancient
literary sources to be the son of a Greek refugee and an Etruscan mother.) Their names refer to the Etruscan town of Tarquinia.
</item 24>

<item 25>
Religion in ancient Rome
In the wake of religious riots in Egypt, the emperor Decius decreed that all subjects of the Empire must actively seek to benefit the state through witnessed
and certified sacrifice to "ancestral gods" or suffer a penalty: only Jews were exempt. Decius' edict appealed to whatever common mos maiores might reunite a
politically and socially fractured Empire and its multitude of cults; no ancestral gods were specified by name. The fulfillment of sacrificial obligation by
loyal subjects would define them and their gods as Roman. Roman oaths of loyalty were traditionally collective; the Decian oath has been interpreted as a design
to root out individual subversives and suppress their cults, but apostasy was sought, rather than capital punishment. A year after its due deadline, the edict
expired.
</item 25>

<item 26>
Middle Ages
By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
</item 26>

<item 27>
Normans
The Norman dynasty had a major political, cultural and military impact on medieval Europe and even the Near East. The Normans were famed for their martial
spirit and eventually for their Christian piety, becoming exponents of the Catholic orthodoxy into which they assimilated. They adopted the Gallo-Romance
language of the Frankish land they settled, their dialect becoming known as Norman, Normaund or Norman French, an important literary language. The Duchy of
Normandy, which they formed by treaty with the French crown, was a great fief of medieval France, and under Richard I of Normandy was forged into a cohesive and
formidable principality in feudal tenure. The Normans are noted both for their culture, such as their unique Romanesque architecture and musical traditions, and
for their significant military accomplishments and innovations. Norman adventurers founded the Kingdom of Sicily under Roger II after conquering southern Italy
on the Saracens and Byzantines, and an expedition on behalf of their duke, William the Conqueror, led to the Norman conquest of England at the Battle of
Hastings in 1066.
</item 27>

<item 28>
Middle Ages
Depopulation, deurbanisation, invasion, and movement of peoples, which had begun in Late Antiquity, continued in the Early Middle Ages. The barbarian invaders,
including various Germanic peoples, formed new kingdoms in what remained of the Western Roman Empire. In the 7th century, North Africa and the Middle East—once
part of the Eastern Roman Empire—came under the rule of the Caliphate, an Islamic empire, after conquest by Muhammad's successors. Although there were
substantial changes in society and political structures, the break with Antiquity was not complete. The still-sizeable Byzantine Empire survived in the east and
remained a major power. The empire's law code, the Code of Justinian, was rediscovered in Northern Italy in 1070 and became widely admired later in the Middle
Ages. In the West, most kingdoms incorporated the few extant Roman institutions. Monasteries were founded as campaigns to Christianise pagan Europe continued.
The Franks, under the Carolingian dynasty, briefly established the Carolingian Empire during the later 8th and early 9th century.
</item 28>

<item 29>
Catellus
Catellus () was a legendary king of the Britons, as recounted in Geoffrey of Monmouth's work "Historia Regum Britanniae". According to Geoffrey, he was the son
of King Gerennus and was succeeded by his son, Millus. In some versions of the "Brut y Brenhinedd", a series of Welsh versions of Geoffrey's "Historia",
Catellus is succeeded by his son Coel, who is then succeeded by his own son Porrex II.
</item 29>

<item 30>
Roman conquest of Britain
The Roman conquest of Britain was a gradual process, beginning effectively in AD 43 under Emperor Claudius, whose general Aulus Plautius served as first
governor of Roman Britain (Latin: Britannia). Great Britain had already frequently been the target of invasions, planned and actual, by forces of the Roman
Republic and Roman Empire. In common with other regions on the edge of the empire, Britain had enjoyed diplomatic and trading links with the Romans in the
century since Julius Caesar's expeditions in 55 and 54 BC, and Roman economic and cultural influence was a significant part of the British late pre-Roman Iron
Age, especially in the south.
</item 30>

<item 31>
Middle Ages
The ecclesiastical structure of the Roman Empire survived the movements and invasions in the west mostly intact, but the papacy was little regarded, and few of
the western bishops looked to the bishop of Rome for religious or political leadership. Many of the popes prior to 750 were more concerned with Byzantine
affairs and eastern theological controversies. The register, or archived copies of the letters, of Pope Gregory the Great (pope 590–604) survived, and of those
more than 850 letters, the vast majority were concerned with affairs in Italy or Constantinople. The only part of Western Europe where the papacy had influence
was Britain, where Gregory had sent the Gregorian mission in 597 to convert the Anglo-Saxons to Christianity. Irish missionaries were most active in Western
Europe between the 5th and the 7th centuries, going first to England and Scotland and then on to the continent. Under such monks as Columba (d. 597) and
Columbanus (d. 615), they founded monasteries, taught in Latin and Greek, and authored secular and religious works.
</item 31>

<item 32>
Heresy
Constantine the Great, who along with Licinius had decreed toleration of Christianity in the Roman Empire by what is commonly called the "Edict of Milan", and
was the first Roman Emperor baptized, set precedents for later policy. By Roman law the Emperor was Pontifex Maximus, the high priest of the College of Pontiffs
(Collegium Pontificum) of all recognized religions in ancient Rome. To put an end to the doctrinal debate initiated by Arius, Constantine called the first of
what would afterwards be called the ecumenical councils and then enforced orthodoxy by Imperial authority.
</item 32>

<item 33>
Galicia (Spain)
The Roman legions first entered the area under Decimus Junius Brutus in 137–136 BC, but the country was only incorporated into the Roman Empire by the time of
Augustus (29 BC – 19 BC). The Romans were interested in Galicia mainly for its mineral resources, most notably gold. Under Roman rule, most Galician hillforts
began to be – sometimes forcibly – abandoned, and Gallaeci served frequently in the Roman army as auxiliary troops. Romans brought new technologies, new travel
routes, new forms of organizing property, and a new language; latin. The Roman Empire established its control over Galicia through camps (castra) as Aquis
Querquennis, Ciadella camp or Lucus Augusti (Lugo), roads (viae) and monuments as the lighthouse known as Tower of Hercules, in Corunna, but the remoteness and
lesser interest of the country since the 2nd century of our era, when the gold mines stopped being productive, led to a lesser degree of Romanization.
</item 33>

<item 34>
Middle Ages
At the emperor's death, the Byzantines had control of most of Italy, North Africa, and a small foothold in southern Spain. Justinian's reconquests have been
criticised by historians for overextending his realm and setting the stage for the Muslim conquests, but many of the difficulties faced by Justinian's
successors were due not just to over-taxation to pay for his wars but to the essentially civilian nature of the empire, which made raising troops difficult.
</item 34>

<item 35>
Czech language
Around the sixth century AD, a tribe of Slavs arrived in a portion of Central Europe. According to legend they were led by a hero named Čech, from whom the word
"Czech" derives. The ninth century brought the state of Great Moravia, whose first ruler (Rastislav of Moravia) invited Byzantine ruler Michael III to send
missionaries in an attempt to reduce the influence of East Francia on religious and political life in his country. These missionaries, Constantine and
Methodius, helped to convert the Czechs from traditional Slavic paganism to Christianity and established a church system. They also brought the Glagolitic
alphabet to the West Slavs, whose language was previously unwritten. This language, later known as Proto-Czech, was beginning to separate from its fellow West
Slavic hatchlings Proto-Slovak, Proto-Polish and Proto-Sorbian. Among other features, Proto-Czech was marked by its ephemeral use of the voiced velar fricative
consonant (/ɣ/) and consistent stress on the first syllable.
</item 35>

<item 36>
Septimius Severus
Septimius Severus (; ; 11 April 145 – 4 February 211), also known as Severus, was Roman emperor from 193 to 211. He was born in Leptis Magna in the Roman
province of Africa. As a young man he advanced through the "cursus honorum"—the customary succession of offices—under the reigns of Marcus Aurelius and
Commodus. Severus seized power after the death of Emperor Pertinax in 193 during the Year of the Five Emperors.
</item 36>

<item 37>
Roman Republic
The exact date of transition can be a matter of interpretation. Historians have variously proposed Julius Caesar's crossing of the Rubicon River in 49 BC,
Caesar's appointment as dictator for life in 44 BC, and the defeat of Mark Antony and Cleopatra at the Battle of Actium in 31 BC. However, most use the same
date as did the ancient Romans themselves, the Roman Senate's grant of extraordinary powers to Octavian and his adopting the title Augustus in 27 BC, as the
defining event ending the Republic.
</item 37>

<item 38>
Old English
A later literary standard, dating from the later 10th century, arose under the influence of Bishop Æthelwold of Winchester, and was followed by such writers as
the prolific Ælfric of Eynsham ("the Grammarian"). This form of the language is known as the "Winchester standard", or more commonly as Late West Saxon. It is
considered to represent the "classical" form of Old English. It retained its position of prestige until the time of the Norman Conquest, after which English
ceased for a time to be of importance as a literary language.
</item 38>

<item 39>
Slavs
The word slovo ("word") and the related slava ("fame") and slukh ("hearing") originate from the Proto-Indo-European root *ḱlew- ("be spoken of, fame"), cognate
with Ancient Greek κλῆς (klês - "famous"), whence the name Pericles, and Latin clueo ("be called"), and English loud.
</item 39>

<item 40>
Eldol
Eldol () is a legendary king of Britain in Geoffrey of Monmouth's c. 1136 work "Historia Regum Britanniae" ("The History of the Kings of Britain").
</item 40>

<item 41>
Kingdom of Bohemia
After the dissolution of the Holy Roman Empire in 1806, the territory became part of the Habsburg Austrian Empire, and subsequently the Austro-Hungarian Empire
from 1867. Bohemia retained its name and formal status as a separate Kingdom of Bohemia until 1918, known as a crown land within the Austro-Hungarian Empire,
and its capital Prague was one of the empire's leading cities. The Czech language (called the Bohemian language in English usage until the 19th century) was the
main language of the Diet and the nobility until 1627 (after the Bohemian Revolt was suppressed). German was then formally made equal with Czech and eventually
prevailed as the language of the Diet until the Czech National Revival in the 19th century. German was also widely used as the language of administration in
many towns after the return of Germans immigrated and populated some areas of the country in the 13th century after the Migration Period. The royal court used
the Czech, Latin, and German languages, depending on the ruler and period.
</item 41>

<item 42>
Old English
Old English is a West Germanic language, developing out of Ingvaeonic (also known as North Sea Germanic) dialects from the 5th century. It came to be spoken
over most of the territory of the Anglo-Saxon kingdoms which became the Kingdom of England. This included most of present-day England, as well as part of what
is now southeastern Scotland, which for several centuries belonged to the Anglo-Saxon kingdom of Northumbria. Other parts of the island – Wales and most of
Scotland – continued to use Celtic languages, except in the areas of Scandinavian settlements where Old Norse was spoken. Celtic speech also remained
established in certain parts of England: Medieval Cornish was spoken all over Cornwall and in adjacent parts of Devon, while Cumbric survived perhaps to the
12th century in parts of Cumbria, and Welsh may have been spoken on the English side of the Anglo-Welsh border. Norse was also widely spoken in the parts of
England which fell under Danish law.
</item 42>

<item 43>
Anno Domini
On the continent of Europe, Anno Domini was introduced as the era of choice of the Carolingian Renaissance by the English cleric and scholar Alcuin in the late
eighth century. Its endorsement by Emperor Charlemagne and his successors popularizing the use of the epoch and spreading it throughout the Carolingian Empire
ultimately lies at the core of the system's prevalence. According to the Catholic Encyclopedia, popes continued to date documents according to regnal years for
some time, but usage of AD gradually became more common in Roman Catholic countries from the 11th to the 14th centuries. In 1422, Portugal became the last
Western European country to switch to the system begun by Dionysius. Eastern Orthodox countries only began to adopt AD instead of the Byzantine calendar in 1700
when Russia did so, with others adopting it in the 19th and 20th centuries.
</item 43>

<item 44>
Holy Roman Emperor
Emperor of the Holy Roman Empire Romanorum Imperator Imperial Double - headed Reichsadler used by the Habsburg emperors of the early modern period Last in
Office Francis II 5 July 1792 -- 6 August 1806 Details Style His Imperial Majesty First monarch Charlemagne Last monarch Francis II Formation 25 December 800
Abolition 6 August 1806 Appointer see Coronation of the Holy Roman Emperor
</item 44>

<item 45>
Charlemagne
Charlemagne (/ ˈʃɑːrləmeɪn /) or Charles the Great (2 April 742 -- 28 January 814), numbered Charles I, was King of the Franks from 768, King of the Lombards
from 774 and Holy Roman Emperor from 800. He united much of Europe during the early Middle Ages. He was the first recognised emperor in western Europe since the
fall of the Western Roman Empire three centuries earlier. The expanded Frankish state that Charlemagne founded is called the Carolingian Empire.
</item 45>

<item 46>
Palermo
The city was founded in 734 BC by the Phoenicians as Ziz ('flower'). Palermo then became a possession of Carthage, before becoming part of the Roman Republic,
the Roman Empire and eventually part of the Byzantine Empire, for over a thousand years. The Greeks named the city Panormus meaning 'complete port'. From 831 to
1072 the city was under Arab rule during the Emirate of Sicily when the city first became a capital. The Arabs shifted the Greek name into Balarm, the root for
Palermo's present-day name. Following the Norman reconquest, Palermo became the capital of a new kingdom (from 1130 to 1816), the Kingdom of Sicily and the
capital of the Holy Roman Empire under Frederick II Holy Roman Emperor and Conrad IV of Germany, King of the Romans. Eventually Sicily would be united with the
Kingdom of Naples to form the Kingdom of the Two Sicilies until the Italian unification of 1860.
</item 46>

<item 47>
Virgil
In the Middle Ages, Virgil's reputation was such that it inspired legends associating him with magic and prophecy. From at least the 3rd century, Christian
thinkers interpreted Eclogues 4, which describes the birth of a boy ushering in a golden age, as a prediction of Jesus' birth. As such, Virgil came to be seen
on a similar level as the Hebrew prophets of the Bible as one who had heralded Christianity.
</item 47>

<item 48>
Antonia the Elder
Antonia Major also known as Julia Antonia Major (Latin: Antonia Maior, "PIR" A 884) (born August/September 39 BC), also known as Antonia the Elder, was a
daughter of Triumvir Mark Antony and Octavia the Younger and a relative of the first Roman emperors of the Julio-Claudian dynasty. She was a niece of the first
emperor Augustus, step cousin of the emperor Tiberius, paternal great-aunt of the emperor Caligula, maternal aunt and great-aunt-in law of the emperor Claudius,
and paternal grandmother and maternal great-great aunt of the emperor Nero.
</item 48>

<item 49>
Middle Ages
Chivalry and the ethos of courtly love developed in royal and noble courts. This culture was expressed in the vernacular languages rather than Latin, and
comprised poems, stories, legends, and popular songs spread by troubadours, or wandering minstrels. Often the stories were written down in the chansons de
geste, or "songs of great deeds", such as The Song of Roland or The Song of Hildebrand. Secular and religious histories were also produced. Geoffrey of Monmouth
(d. c. 1155) composed his Historia Regum Britanniae, a collection of stories and legends about Arthur. Other works were more clearly history, such as Otto von
Freising's (d. 1158) Gesta Friderici Imperatoris detailing the deeds of Emperor Frederick Barbarossa, or William of Malmesbury's (d. c. 1143) Gesta Regum on the
kings of England.
</item 49>

<item 50>
House of Luxembourg
The House of Luxembourg (; ) was a late medieval European royal family, whose members between 1308 and 1437 ruled as King of the Romans and Holy Roman Emperors
as well as Kings of Bohemia ("Čeští králové, König von Böhmen") and Hungary. Their rule over the Holy Roman Empire was twice interrupted by the rival House of
Wittelsbach.
</item 50>
=== END ITEM id=74ec75e7ee0cf783 ===

=== ITEM id=b9b4d4d4e47b921a ===
Gold sentences and facts:
Sentence 0: Baskin-Robbins is an American chain of ice cream and cake specialty shop restaurants. Based in Canton, Massachusetts, it was founded in 1945 by Burt Baskin and Irv Robbins in Glendale, California. It claims to be the world's largest chain of ice cream specialty stores, with 7,500 locations, including nearly 2,500 shops in the United States and over 5,000 in other countries as of December 28, 2013. Baskin-Robbins sells ice cream in nearly 50 countries.
  Fact 0.0: Baskin-Robbins is an American chain of ice cream and cake specialty shop restaurants.
  Fact 0.1: Baskin-Robbins is based in Canton, Massachusetts.
  Fact 0.2: Baskin-Robbins was founded in 1945 by Burt Baskin and Irv Robbins in Glendale, California.
  Fact 0.3: Baskin-Robbins claims to be the world's largest chain of ice cream specialty stores.
  Fact 0.4: Baskin-Robbins had 7,500 locations as of December 28, 2013.
  Fact 0.5: Baskin-Robbins had nearly 2,500 shops in the United States as of December 28, 2013.
  Fact 0.6: Baskin-Robbins had over 5,000 shops in other countries as of December 28, 2013.
  Fact 0.7: Baskin-Robbins sells ice cream in nearly 50 countries.
Sentence 1: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American River! ''
  Fact 1.0: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan.
  Fact 1.1: Brannan hurriedly set up a store to sell gold prospecting supplies.
  Fact 1.2: Brannan walked through the streets of San Francisco holding aloft a vial of gold.
  Fact 1.3: Brannan shouted "Gold! Gold! Gold from the American River!"
Sentence 2: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father, John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
  Fact 2.0: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848.
  Fact 2.1: Sacramento was founded around an embarcadero.
  Fact 2.2: John Sutter, Sr. constructed the embarcadero a few years prior.
  Fact 2.3: The embarcadero was at the confluence of the American and Sacramento Rivers.
Sentence 3: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified School District, and was formerly part of the Grant Unified School District.
  Fact 3.0: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA.
  Fact 3.1: Rio Linda High School has an enrollment of 2,035 students.
  Fact 3.2: Rio Linda High School is part of the Twin Rivers Unified School District.
  Fact 3.3: Rio Linda High School was formerly part of the Grant Unified School District.

Retrieved items:
<item 1>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 1>

<item 2>
Baskin-Robbins Australia
Baskin-Robbins Australia is a wholly owned and operated subsidiary of Dunkin' Brands, the parent company of Baskin-Robbins and Dunkin' Donuts. Baskin-Robbins is
the global chain of ice cream parlors founded by Burt Baskin and Irv Robbins in 1945. There are now more than 6,700 Baskin-Robbins restaurants around the world.
</item 2>

<item 3>
Baskin-Robbins
Baskin-Robbins is an American chain of ice cream and cake specialty shop restaurants. Based in Canton, Massachusetts, it was founded in 1945 by Burt Baskin and
Irv Robbins in Glendale, California. It claims to be the world's largest chain of ice cream specialty stores, with 7,500 locations, including nearly 2,500 shops
in the United States and over 5,000 in other countries as of December 28, 2013. Baskin-Robbins sells ice cream in nearly 50 countries.
</item 3>

<item 4>
California Gold Rush
Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store
to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American
River! ''
</item 4>

<item 5>
Baskin, Louisiana
Baskin is a village in Franklin Parish, Louisiana, United States. The population was 254 at the 2010 census, up from 188 in 2000. Baskin is located north of the
parish seat of Winnsboro.
</item 5>

<item 6>
Salt Lake City
The Mormon pioneers organized a new state called Deseret and petitioned for its recognition in 1849. The United States Congress rebuffed the settlers in 1850
and established the Utah Territory, vastly reducing its size, and designated Fillmore as its capital city. Great Salt Lake City replaced Fillmore as the
territorial capital in 1858, and the name was later abbreviated to Salt Lake City. The city's population continued to swell with an influx of Mormon converts
and Gold Rush gold seekers, making it one of the most populous cities in the American Old West.
</item 6>

<item 7>
Gold Hill, North Carolina
Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River
and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
</item 7>

<item 8>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 8>

<item 9>
Klondike Gold Rush
The Klondike Gold Rush was a migration by an estimated 100,000 prospectors to the Klondike region of the Yukon in north - western Canada between 1896 and 1899.
Gold was discovered there by local miners on August 16, 1896, and, when news reached Seattle and San Francisco the following year, it triggered a stampede of
prospectors. Some became wealthy, but the majority went in vain. It has been immortalized in photographs, books, films, and artifacts.
</item 9>

<item 10>
Mother lode
In the United States, Mother Lode is most famously the name given to a long alignment of hard - rock gold deposits stretching northwest - southeast in the
Sierra Nevada of California. It was discovered in the early 1850s, during the California gold rush. The California Mother Lode is a zone from 1.5 to 6
kilometres (0.93 to 3.73 mi) wide and 190 kilometres (120 mi) long, between Georgetown on the north and Mormon Bar on the south.
</item 10>
=== END ITEM id=b9b4d4d4e47b921a ===

=== ITEM id=009a162f4161b01d ===
Gold sentences and facts:
Sentence 0: Venice Italian: Venezia Comune Comune di Venezia A collage of Venice: at the top left is the Piazza San Marco, followed by a view of the city, then the Grand Canal, and (smaller) the interior of La Fenice and, finally, the Island of San Giorgio Maggiore. Flag Venice Location of Venice in Veneto Venice Venice (Italy) Venice Venice (Europe) Show map of Veneto Show map of Italy Show map of Europe Show all Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N 12.33583 ° E ﻿ / 45.43750; 12.33583 Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N 12.33583 ° E ﻿ / 45.43750; 12.33583 Country Italy Region Veneto Metropolitan city Venice (VE) Frazioni Chirignago, Favaro Veneto, Mestre, Marghera, Murano, Burano, Giudecca, Lido, Zelarino Government Mayor Luigi Brugnaro (independent) Area Total 414.57 km (160.07 sq mi) Elevation 1 m (3 ft) Population (2018) Total 260,897 Density 630 / km (1,600 / sq mi) Demonym (s) (it) Veneziano, pl. Veneziani (en) Venetian, pl. Venetians Time zone UTC + 1 (CET) Summer (DST) UTC + 2 (CEST) Postal code 30100 Dialing code 041 ISTAT code 027042 Patron saint St. Mark the Evangelist Saint day 25 April Website Official website
  Fact 0.0: Venice's official name in Italian is Comune di Venezia.
  Fact 0.1: The collage of Venice shows Piazza San Marco at the top left.
  Fact 0.2: The collage shows a view of the city after Piazza San Marco.
  Fact 0.3: The collage shows the Grand Canal.
  Fact 0.4: The collage shows the interior of La Fenice.
  Fact 0.5: The collage shows the Island of San Giorgio Maggiore.
  Fact 0.6: Venice is located in the region of Veneto.
  Fact 0.7: Venice is in the metropolitan city of Venice (VE).
  Fact 0.8: Venice's frazioni include Chirignago, Favaro Veneto, Mestre, Marghera, Murano, Burano, Giudecca, Lido and Zelarino.
  Fact 0.9: Venice's mayor is Luigi Brugnaro, who is independent.
  Fact 0.10: Venice's total area is 414.57 km (160.07 sq mi).
  Fact 0.11: Venice's elevation is 1 m (3 ft).
  Fact 0.12: Venice's population in 2018 was 260,897.
  Fact 0.13: Venice's density is 630 per km (1,600 per sq mi).
  Fact 0.14: The Italian demonym for Venice is Veneziano, plural Veneziani.
  Fact 0.15: The English demonym for Venice is Venetian, plural Venetians.
  Fact 0.16: Venice is in the UTC+1 (CET) time zone.
  Fact 0.17: Venice observes summer daylight saving time of UTC+2 (CEST).
  Fact 0.18: Venice's postal code is 30100.
  Fact 0.19: Venice's dialing code is 041.
  Fact 0.20: Venice's ISTAT code is 027042.
  Fact 0.21: Venice's patron saint is St. Mark the Evangelist.
  Fact 0.22: Venice's saint day is 25 April.
  Fact 0.23: Venice has an official website.
Sentence 1: Venice (/ ˈvɛnɪs /, VEN - iss; Italian: Venezia (veˈnɛttsja) (listen); Venetian: Venesia, Venexia (veˈnɛsja)) is a city in northeastern Italy and the capital of the Veneto region. It is situated across a group of 118 small islands that are separated by canals and linked by 400 bridges. The islands are located in the shallow Venetian Lagoon, an enclosed bay that lies between the mouths of the Po and the Piave rivers (more exactly between the Brenta and the Sile). Parts of Venice are renowned for the beauty of their settings, their architecture, and artwork. The lagoon and a part of the city are listed as a UNESCO World Heritage Site.
  Fact 1.0: Venice is a city in northeastern Italy.
  Fact 1.1: Venice is the capital of the Veneto region.
  Fact 1.2: Venice's Italian name is Venezia.
  Fact 1.3: Venice's Venetian names are Venesia and Venexia.
  Fact 1.4: Venice is situated across a group of 118 small islands.
  Fact 1.5: The islands of Venice are separated by canals.
  Fact 1.6: The islands of Venice are linked by 400 bridges.
  Fact 1.7: The islands are located in the shallow Venetian Lagoon.
  Fact 1.8: The Venetian Lagoon is an enclosed bay.
  Fact 1.9: The Venetian Lagoon lies between the mouths of the Po and the Piave rivers.
  Fact 1.10: More exactly, the Venetian Lagoon lies between the Brenta and the Sile.
  Fact 1.11: Parts of Venice are renowned for the beauty of their settings.
  Fact 1.12: Parts of Venice are renowned for their architecture.
  Fact 1.13: Parts of Venice are renowned for their artwork.
  Fact 1.14: The Venetian lagoon is listed as a UNESCO World Heritage Site.
  Fact 1.15: A part of the city of Venice is listed as a UNESCO World Heritage Site.

Retrieved items:
<item 1>
Venice
Venice (/ ˈvɛnɪs /, VEN - iss; Italian: Venezia (veˈnɛttsja) (listen); Venetian: Venesia, Venexia (veˈnɛsja)) is a city in northeastern Italy and the capital of
the Veneto region. It is situated across a group of 118 small islands that are separated by canals and linked by 400 bridges. The islands are located in the
shallow Venetian Lagoon, an enclosed bay that lies between the mouths of the Po and the Piave rivers (more exactly between the Brenta and the Sile). Parts of
Venice are renowned for the beauty of their settings, their architecture, and artwork. The lagoon and a part of the city are listed as a UNESCO World Heritage
Site.
</item 1>

<item 2>
History of Rome
At the peak of Roman imperial power in the 2nd century, the population of the city numbered about a million people, a size that it never attained again until
its becoming the capital of the Republic of Italy in 1946; close to three percent of the population of the empire lived within its limits. Following the Crisis
of the Third Century and the transfer of the imperial capital to Constantinople in AD 330, Rome entered a period of gradual decline.
</item 2>

<item 3>
Venice
Venice Italian: Venezia Comune Comune di Venezia A collage of Venice: at the top left is the Piazza San Marco, followed by a view of the city, then the Grand
Canal, and (smaller) the interior of La Fenice and, finally, the Island of San Giorgio Maggiore. Flag Venice Location of Venice in Veneto Venice Venice (Italy)
Venice Venice (Europe) Show map of Veneto Show map of Italy Show map of Europe Show all Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N
12.33583 ° E ﻿ / 45.43750; 12.33583 Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N 12.33583 ° E ﻿ / 45.43750; 12.33583 Country Italy Region
Veneto Metropolitan city Venice (VE) Frazioni Chirignago, Favaro Veneto, Mestre, Marghera, Murano, Burano, Giudecca,
</item 3>

<item 4>
Valencia
The third largest city in Spain and the 24th most populous municipality in the European Union, Valencia has a population of 809,267 within its administrative
limits on a land area of 134.6 km2 (52 sq mi). The urban area of Valencia extending beyond the administrative city limits has a population of between 1,561,000
and 1,564,145. 1,705,742 or 2,300,000 or 2,516,818 people live in the Valencia metropolitan area. Between 2007 and 2008 there was a 14% increase in the foreign
born population with the largest numeric increases by country being from Bolivia, Romania and Italy.
</item 4>

<item 5>
Mortara, Lombardy
Mortara is a town and "comune" in the region of Lombardy, Italy. It lies between the Agogna and Terdoppio rivers, in the historical district known as Lomellina,
a rice-growing agricultural center. It received the honorary title of city with a royal decree in 1706.
</item 5>

<item 6>
Richmond, Virginia
As of the census of 2000, there were 197,790 people, 84,549 households, and 43,627 families residing in the city. The population density was 3,292.6 people per
square mile (1,271.3/km²). There were 92,282 housing units at an average density of 1,536.2 per square mile (593.1/km²). The racial makeup of the city was 38.3%
White, 57.2% African American, 0.2% Native American, 1.3% Asian, 0.1% Pacific Islander, 1.5% from other races, and 1.5% from two or more races. Hispanic or
Latino of any race were 2.6% of the population.
</item 6>

<item 7>
Rialto Bridge
The Rialto Bridge (Italian: Ponte di Rialto; Venetian: Ponte de Rialto) is the oldest of the four bridges spanning the Grand Canal in Venice, Italy. Connecting
the sestieri (districts) of San Marco and San Polo, it has been rebuilt several times since its first construction as a pontoon bridge in the 12th century, and
is now a significant tourist attraction in the city.
</item 7>

<item 8>
Squinzano
Squinzano (Salentino: ) is a town and "comune" in the province of Lecce in the Apulia region of south-east Italy. It is the twelfth-most populous city in the
province of Lecce.
</item 8>

<item 9>
Vero Beach, Florida
63 km) Water 1.91 sq mi (4.93 km) 14.31% Elevation 13 ft (4 m) Population (2010) City 15,220 Estimate (2016) 16,751 Density 1,464.38 / sq mi (565.42 / km) Metro
130,100 Census Bureau Time zone Eastern (EST) (UTC - 5) Summer (DST) EDT (UTC - 4) ZIP codes 32960 thru 32969 Area code (s) 772 FIPS code 12 - 74150 GNIS
feature ID 0292760 Website http://www.covb.org
</item 9>

<item 10>
Venice
Mestre, Marghera, Murano, Burano, Giudecca, Lido, Zelarino Government Mayor Luigi Brugnaro (independent) Area Total 414.57 km (160.07 sq mi) Elevation 1 m (3
ft) Population (2018) Total 260,897 Density 630 / km (1,600 / sq mi) Demonym (s) (it) Veneziano, pl. Veneziani (en) Venetian, pl. Venetians Time zone UTC + 1
(CET) Summer (DST) UTC + 2 (CEST) Postal code 30100 Dialing code 041 ISTAT code 027042 Patron saint St. Mark the Evangelist Saint day 25 April Website Official
website
</item 10>
=== END ITEM id=009a162f4161b01d ===

=== ITEM id=909007d2c12e5414 ===
Gold sentences and facts:
Sentence 0: University of Miami Latin: Universitas Miamiensis Motto Magna est veritas (Latin) Motto in English Great is the truth Type Private Established 1925; 93 years ago (1925) Academic affiliations NAICU SURA ORAU Endowment $949 million (2017) Budget $3.3 billion (2016) Chairman Richard D. Fain President Julio Frenk Provost Jeffrey Duerk Academic staff 3,045 Administrative staff 10,985 Students 16,801 Undergraduates 10,849 Postgraduates 5,952 Location Coral Gables, Florida, U.S. Campus Suburban Total 453 acres (1.83 km) Colors Orange, Green, White Nickname Hurricanes Sporting affiliations NCAA Division I -- ACC Mascot Sebastian the Ibis Website www.miami.edu
  Fact 0.0: University of Miami's Latin name is Universitas Miamiensis.
  Fact 0.1: University of Miami's motto is Magna est veritas (Latin), meaning "Great is the truth" in English.
  Fact 0.2: University of Miami is a private institution.
  Fact 0.3: University of Miami was established in 1925, 93 years ago (as of 2018).
  Fact 0.4: University of Miami's academic affiliations are NAICU, SURA and ORAU.
  Fact 0.5: University of Miami's endowment was $949 million in 2017.
  Fact 0.6: University of Miami's budget was $3.3 billion in 2016.
  Fact 0.7: University of Miami's chairman is Richard D. Fain.
  Fact 0.8: University of Miami's president is Julio Frenk.
  Fact 0.9: University of Miami's provost is Jeffrey Duerk.
  Fact 0.10: University of Miami has 3,045 academic staff.
  Fact 0.11: University of Miami has 10,985 administrative staff.
  Fact 0.12: University of Miami has 16,801 students.
  Fact 0.13: University of Miami has 10,849 undergraduates.
  Fact 0.14: University of Miami has 5,952 postgraduates.
  Fact 0.15: University of Miami is located in Coral Gables, Florida, U.S.
  Fact 0.16: University of Miami has a suburban campus.
  Fact 0.17: University of Miami's total campus is 453 acres (1.83 km).
  Fact 0.18: University of Miami's colors are orange, green and white.
  Fact 0.19: University of Miami's nickname is Hurricanes.
  Fact 0.20: University of Miami is in the NCAA Division I and the ACC.
  Fact 0.21: University of Miami's mascot is Sebastian the Ibis.
  Fact 0.22: University of Miami's website is www.miami.edu.
Sentence 1: A graduate of the Northwestern University school of speech under Alvina Krause, Clay taught at Oberlin College (1956 - 1957), the University of Miami (1957 - 1961), and the University of South Florida (1961 - 1966). He also headed the Professional Actors Training Programs at Southern Methodist University (1966 - 1986) and the University of Washington (1986 - 1991.) While in Dallas, He founded "Stage #1," a professional acting company, and served as its artistic director for eight years.
  Fact 1.0: Clay is a graduate of the Northwestern University school of speech under Alvina Krause.
  Fact 1.1: Clay taught at Oberlin College from 1956 to 1957.
  Fact 1.2: Clay taught at the University of Miami from 1957 to 1961.
  Fact 1.3: Clay taught at the University of South Florida from 1961 to 1966.
  Fact 1.4: Clay headed the Professional Actors Training Programs at Southern Methodist University from 1966 to 1986.
  Fact 1.5: Clay headed the Professional Actors Training Programs at the University of Washington from 1986 to 1991.
  Fact 1.6: While in Dallas, Clay founded "Stage #1," a professional acting company.
  Fact 1.7: Clay served as artistic director of Stage #1 for eight years.

Retrieved items:
<item 1>
Miami
The city proper is home to less than one-thirteenth of the population of South Florida. Miami is the 42nd-most populous city in the United States. The Miami
metropolitan area, which includes Miami-Dade, Broward and Palm Beach counties, had a combined population of more than 5.5 million people, ranked seventh largest
in the United States, and is the largest metropolitan area in the Southeastern United States. As of 2008[update], the United Nations estimates that the Miami
Urban Agglomeration is the 44th-largest in the world.
</item 1>

<item 2>
Jolly, Texas
Jolly is a city in Clay County, Texas, United States. It is part of the Wichita Falls, Texas Metropolitan Statistical Area. The population was 172 at the 2010
census.
</item 2>

<item 3>
Jack Clay
A graduate of the Northwestern University school of speech under Alvina Krause, Clay taught at Oberlin College (1956 - 1957), the University of Miami (1957 -
1961), and the University of South Florida (1961 - 1966). He also headed the Professional Actors Training Programs at Southern Methodist University (1966 -
1986) and the University of Washington (1986 - 1991.) While in Dallas, He founded "Stage #1," a professional acting company, and served as its artistic director
for eight years.
</item 3>

<item 4>
Clay Center Township, Clay County, Kansas
Clay Center Township is a township in Clay County, Kansas, USA. As of the 2000 census, its population was 368.
</item 4>

<item 5>
Miami
Miami (/maɪˈæmi/; Spanish pronunciation: [maiˈami]) is a city located on the Atlantic coast in southeastern Florida and the seat of Miami-Dade County. The
44th-most populated city proper in the United States, with a population of 430,332, it is the principal, central, and most populous city of the Miami
metropolitan area, and the second most populous metropolis in the Southeastern United States after Washington, D.C. According to the U.S. Census Bureau, Miami's
metro area is the eighth-most populous and fourth-largest urban area in the United States, with a population of around 5.5 million.
</item 5>

<item 6>
Clement Claiborne Clay
Clement Claiborne Clay (December 13, 1816 – January 3, 1882), also known as C. C. Clay, Jr., was a United States Senator (Democrat) from the state of Alabama
from 1853 to 1861, and a Confederate States Senator from Alabama from 1862 to 1864. His portrait appeared on the Confederate one-dollar note (4th issue and
later).
</item 6>

<item 7>
Clay Center, Kansas
As of the census of 2000, there were 4,564 people, 1,979 households, and 1,258 families residing in the city. The population density was 1,762.4 people per
square mile (680.4/km²). There were 2,191 housing units at an average density of 846.0 per square mile (326.6/km²). The racial makeup of the city was 97.98%
White, 0.64% African American, 0.33% Native American, 0.20% Asian, 0.07% from other races, and 0.79% from two or more races. Hispanic or Latino of any race were
0.53% of the population.
</item 7>

<item 8>
Miami
Miami is a major center, and a leader in finance, commerce, culture, media, entertainment, the arts, and international trade. In 2012, Miami was classified as
an Alpha−World City in the World Cities Study Group's inventory. In 2010, Miami ranked seventh in the United States in terms of finance, commerce, culture,
entertainment, fashion, education, and other sectors. It ranked 33rd among global cities. In 2008, Forbes magazine ranked Miami "America's Cleanest City", for
its year-round good air quality, vast green spaces, clean drinking water, clean streets, and city-wide recycling programs. According to a 2009 UBS study of 73
world cities, Miami was ranked as the richest city in the United States, and the world's fifth-richest city in terms of purchasing power. Miami is nicknamed the
"Capital of Latin America", is the second largest U.S. city with a Spanish-speaking majority, and the largest city with a Cuban-American plurality.
</item 8>

<item 9>
University of Miami
University of Miami Latin: Universitas Miamiensis Motto Magna est veritas (Latin) Motto in English Great is the truth Type Private Established 1925; 93 years
ago (1925) Academic affiliations NAICU SURA ORAU Endowment $949 million (2017) Budget $3.3 billion (2016) Chairman Richard D. Fain President Julio Frenk Provost
Jeffrey Duerk Academic staff 3,045 Administrative staff 10,985 Students 16,801 Undergraduates 10,849 Postgraduates 5,952 Location Coral Gables, Florida, U.S.
Campus Suburban Total 453 acres (1.83 km) Colors Orange, Green, White Nickname Hurricanes Sporting affiliations NCAA Division I -- ACC Mascot Sebastian the Ibis
Website www.miami.edu
</item 9>

<item 10>
Tamiami, Florida
Tamiami is a census-designated place (CDP) in Miami-Dade County, Florida, United States. The population was 55,271 at the 2010 census.
</item 10>
=== END ITEM id=909007d2c12e5414 ===
