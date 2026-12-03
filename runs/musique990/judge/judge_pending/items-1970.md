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

=== ITEM id=2f3ba263a519cf57 ===
Gold sentences and facts:
Sentence 0: Horst Teltschik, Kohl's foreign policy advisor, later recalled that Germany would have paid ``100 billion deutschmarks ''if the Soviets demanded it. The USSR did not make such great demands, however, with Gorbachev stating in February 1990 that`` The Germans must decide for themselves what path they choose to follow''. In May 1990 he repeated his remark in the context of NATO membership while meeting Bush, amazing both the Americans and Germans. This removed the last significant roadblock to Germany being free to choose its international alignments, though Kohl made no secret that he intended for the reunified Germany to inherit West Germany's seats in NATO and the EC.
  Fact 0.0: Horst Teltschik was Kohl's foreign policy advisor.
  Fact 0.1: Horst Teltschik later recalled that Germany would have paid 100 billion deutschmarks if the Soviets demanded it.
  Fact 0.2: The USSR did not make such great demands.
  Fact 0.3: Gorbachev stated in February 1990 that 'The Germans must decide for themselves what path they choose to follow'.
  Fact 0.4: In May 1990, Kohl repeated his remark in the context of NATO membership while meeting Bush.
  Fact 0.5: Kohl's May 1990 remark amazed both the Americans and Germans.
  Fact 0.6: Kohl's remark removed the last significant roadblock to Germany being free to choose its international alignments.
  Fact 0.7: Kohl made no secret that he intended for the reunified Germany to inherit West Germany's seats in NATO.
  Fact 0.8: Kohl made no secret that he intended for the reunified Germany to inherit West Germany's seats in the EC.
Sentence 1: The Warsaw Treaty's organization was two-fold: the Political Consultative Committee handled political matters, and the Combined Command of Pact Armed Forces controlled the assigned multi-national forces, with headquarters in Warsaw, Poland. Furthermore, the Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization which commands and controls all the military forces of the member countries was also a First Deputy Minister of Defense of the USSR, and the Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of the USSR. Therefore, although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
  Fact 1.0: The Warsaw Treaty's organization was two-fold.
  Fact 1.1: The Political Consultative Committee handled political matters.
  Fact 1.2: The Combined Command of Pact Armed Forces controlled the assigned multi-national forces.
  Fact 1.3: The Combined Command of Pact Armed Forces had headquarters in Warsaw, Poland.
  Fact 1.4: The Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization commands and controls all the military forces of the member countries.
  Fact 1.5: The Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Minister of Defense of the USSR.
  Fact 1.6: The Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of the USSR.
  Fact 1.7: The Warsaw Treaty Organization was ostensibly an international collective security alliance.
  Fact 1.8: The USSR dominated the Warsaw Treaty armed forces.
Sentence 2: A week after the implementation of the no-fly zone, NATO announced that it would be enforced. On 30 April a NATO airstrike killed Gaddafi's sixth son and three of his grandsons in Tripoli, though Gaddafi and his wife were unharmed. Western officials remained divided over whether Gaddafi was a legitimate military target under the U.N. Security Council resolution. U.S. Secretary of Defense Robert Gates said that NATO was "not targeting Gaddafi specifically" but that his command-and-control facilities were legitimate targets—including a facility inside his sprawling Tripoli compound that was hit with airstrikes on 25 April.
  Fact 2.0: A week after the implementation of the no-fly zone, NATO announced that it would be enforced.
  Fact 2.1: On 30 April, a NATO airstrike killed Gaddafi's sixth son.
  Fact 2.2: On 30 April, a NATO airstrike killed three of Gaddafi's grandsons in Tripoli.
  Fact 2.3: Gaddafi and his wife were unharmed by the 30 April NATO airstrike.
  Fact 2.4: Western officials remained divided over whether Gaddafi was a legitimate military target under the U.N. Security Council resolution.
  Fact 2.5: U.S. Secretary of Defense Robert Gates said that NATO was 'not targeting Gaddafi specifically'.
  Fact 2.6: Robert Gates said that Gaddafi's command-and-control facilities were legitimate targets.
  Fact 2.7: A facility inside Gaddafi's sprawling Tripoli compound was hit with airstrikes on 25 April.
Sentence 3: Hero of Socialist Labour () was an honorary title in Albania and other Warsaw Pact countries. It was the highest degree of distinction for exceptional achievements in national economy and culture. It provided a similar status to the title People's Hero of Albania that was awarded for heroic deeds, but unlike the latter, was awarded to citizens who contributed to the development of Albania's industry, agriculture, transportation, trade, science and technology and promoted the might and the glory of Albania.
  Fact 3.0: Hero of Socialist Labour was an honorary title in Albania and other Warsaw Pact countries.
  Fact 3.1: Hero of Socialist Labour was the highest degree of distinction for exceptional achievements in national economy and culture.
  Fact 3.2: Hero of Socialist Labour provided a similar status to the title People's Hero of Albania.
  Fact 3.3: The title People's Hero of Albania was awarded for heroic deeds.
  Fact 3.4: Unlike People's Hero of Albania, Hero of Socialist Labour was awarded to citizens who contributed to the development of Albania's industry, agriculture, transportation, trade, science and technology.
  Fact 3.5: Hero of Socialist Labour was awarded to citizens who promoted the might and the glory of Albania.

Retrieved items:
<item 1>
History of Germany (1945–1990)
The intended governing body of Germany was called the Allied Control Council. The commanders - in - chief exercised supreme authority in their respective zones
and acted in concert on questions affecting the whole country. Berlin, which lay in the Soviet (eastern) sector, was also divided into four sectors with the
Western sectors later becoming West Berlin and the Soviet sector becoming East Berlin, capital of East Germany.
</item 1>

<item 2>
Josip Broz Tito
Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments.
For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's
neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile
after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala
under Kjell Eugenio Laugerud García.
</item 2>

<item 3>
Modern history
The Soviet Union created the Eastern Bloc of countries that it occupied, annexing some as Soviet Socialist Republics and maintaining others as satellite states
that would later form the Warsaw Pact. The United States and various western European countries began a policy of "containment" of communism and forged myriad
alliances to this end, including NATO. Several of these western countries also coordinated efforts regarding the rebuilding of western Europe, including western
Germany, which the Soviets opposed. In other regions of the world, such as Latin America and Southeast Asia, the Soviet Union fostered communist revolutionary
movements, which the United States and many of its allies opposed and, in some cases, attempted to "roll back". Many countries were prompted to align themselves
with the nations that would later form either NATO or the Warsaw Pact, though other movements would also emerge.
</item 3>

<item 4>
Muammar Gaddafi
After Nasser died in November 1970, his successor, Anwar Sadat, suggested that rather than a unified state, they create a political federation, implemented in
April 1971; in doing so, Egypt, Syria and Sudan got large grants of Libyan oil money. In February 1972, Gaddafi and Sadat signed an unofficial charter of
merger, but it was never implemented as relations broke down the following year. Sadat became increasingly wary of Libya's radical direction, and the September
1973 deadline for implementing the Federation passed by with no action taken.
</item 4>

<item 5>
History of Germany (1945–1990)
The Cold War divided Germany between the Allies in the west and Soviets in the east. Germans had little voice in government until 1949 when two states emerged:
</item 5>

<item 6>
German reunification
The German reunification (German: Deutsche Wiedervereinigung) was the process in 1990 in which the German Democratic Republic (GDR (German: DDR) / East Germany)
became part of the Federal Republic of Germany (FRG (German: BRD) / West Germany) to form the reunited nation of Germany, and when Berlin reunited into a single
city, as provided by its then Grundgesetz constitution Article 23. The end of the unification process is officially referred to as German unity (German:
Deutsche Einheit), celebrated on 3 October (German Unity Day) (German: Tag der deutschen Einheit). Following German reunification, Berlin was once again
designated as the capital of united Germany.
</item 6>

<item 7>
German reunification
Horst Teltschik, Kohl's foreign policy advisor, later recalled that Germany would have paid ``100 billion deutschmarks ''if the Soviets demanded it. The USSR
did not make such great demands, however, with Gorbachev stating in February 1990 that`` The Germans must decide for themselves what path they choose to
follow''. In May 1990 he repeated his remark in the context of NATO membership while meeting Bush, amazing both the Americans and Germans. This removed the last
significant roadblock to Germany being free to choose its international alignments, though Kohl made no secret that he intended for the reunified Germany to
inherit West Germany's seats in NATO and the EC.
</item 7>

<item 8>
Muammar Gaddafi
The son of an impoverished Bedouin goat herder, Gaddafi became involved in politics while at school in Sabha, subsequently enrolling in the Royal Military
Academy, Benghazi. Founding a revolutionary cell within the military, in 1969 they seized power from the absolute monarchy of King Idris in a bloodless coup.
Becoming Chairman of the governing Revolutionary Command Council (RCC), Gaddafi abolished the monarchy and proclaimed the Republic. Ruling by decree, he
implemented measures to remove what he viewed as foreign imperialist influence from Libya, and strengthened ties to Arab nationalist governments. Intent on
pushing Libya towards "Islamic socialism", he introduced sharia as the basis for the legal system and nationalized the oil industry, using the increased
revenues to bolster the military, implement social programs and fund revolutionary militants across the world. In 1973 he initiated a "Popular Revolution" with
the formation of General People's Committees (GPCs), purported to be a system of direct democracy, but retained personal control over major decisions. He
outlined his Third International Theory that year, publishing these ideas in The Green Book.
</item 8>

<item 9>
Germany and the United Nations
Both Germanys were admitted as full members of the United Nations (UN) on 18 September 1973. The two countries eventually merged on 3 October 1990, signifying
an end of the Cold war era. Today, Germany is the third largest contributor to the UN budget, after the United States and Japan, with 190 million US dollars, or
roughly 8% of the UN budget for the 2010 - 11 biennial budget.
</item 9>

<item 10>
Arab Islamic Republic
The Arab Islamic Republic ( "") was a proposed unification of Tunisia and Libya in 1974, agreed upon by Libyan head of state Muammar Gaddafi and Tunisian
President Habib Bourguiba. Additional countries — Morocco and Algeria — were later included in the proposal, which was never implemented.
</item 10>

<item 11>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 11>

<item 12>
Josip Broz Tito
In 1934 the Zagreb Provincial Committee sent Tito to Vienna where all the Central Committee of the Communist Party of Yugoslavia had sought refuge. He was
appointed to the Committee and started to appoint allies to him, among them Edvard Kardelj, Milovan Đilas, Aleksandar Ranković and Boris Kidrič. In 1935, Tito
travelled to the Soviet Union, working for a year in the Balkans section of Comintern. He was a member of the Soviet Communist Party and the Soviet secret
police (NKVD). Tito was also involved in recruiting for the Dimitrov Battalion, a group of volunteers serving in the Spanish Civil War. In 1936, the Comintern
sent "Comrade Walter" (i.e. Tito) back to Yugoslavia to purge the Communist Party there. In 1937, Stalin had the Secretary-General of the CPY, Milan Gorkić,
murdered in Moscow. Subsequently Tito was appointed Secretary-General of the still-outlawed CPY.
</item 12>

<item 13>
Josip Broz Tito
On 6 April 1941, German forces, with Hungarian and Italian assistance, launched an invasion of Yugoslavia. On 10 April 1941, Slavko Kvaternik proclaimed the
Independent State of Croatia, and Tito responded by forming a Military Committee within the Central Committee of the Yugoslav Communist Party. Attacked from all
sides, the armed forces of the Kingdom of Yugoslavia quickly crumbled. On 17 April 1941, after King Peter II and other members of the government fled the
country, the remaining representatives of the government and military met with the German officials in Belgrade. They quickly agreed to end military resistance.
On 1 May 1941, Tito issued a pamphlet calling on the people to unite in a battle against the occupation. On 27 June 1941, the Central Committee of the Communist
Party of Yugoslavia appointed Tito Commander in Chief of all project national liberation military forces. On 1 July 1941, the Comintern sent precise
instructions calling for immediate action.
</item 13>

<item 14>
Greece
Greece was eventually occupied by the Nazis who proceeded to administer Athens and Thessaloniki, while other regions of the country were given to Nazi Germany's
partners, Fascist Italy and Bulgaria. The occupation brought about terrible hardships for the Greek civilian population. Over 100,000 civilians died of
starvation during the winter of 1941–1942, tens of thousands more died because of reprisals by Nazis and collaborators, the country's economy was ruined and the
great majority of Greek Jews were deported and murdered in Nazi concentration camps. The Greek Resistance, one of the most effective resistance movements in
Europe fought vehemently against the Nazis and their collaborators. The German occupiers committed numerous atrocities, mass executions, and wholesale slaughter
of civilians and destruction of towns and villages in reprisals. In the course of the concerted anti-guerrilla campaign, hundreds of villages were
systematically torched and almost 1,000,000 Greeks left homeless. In total, the Germans executed some 21,000 Greeks, the Bulgarians 40,000 and the Italians
9,000.
</item 14>

<item 15>
Germany
The German government sees development policy as a joint responsibility of the international community. It was the world's third biggest aid donor in 2009 after
the United States and France.In 1999, Chancellor Gerhard Schröder's government defined a new basis for German foreign policy by taking part in the NATO
decisions surrounding the Kosovo War and by sending German troops into combat for the first time since 1945. The governments of Germany and the United States
are close political allies. Cultural ties and economic interests have crafted a bond between the two countries resulting in Atlanticism.
</item 15>

<item 16>
Somalis
Following World War II, Britain retained control of both British Somaliland and Italian Somaliland as protectorates. In 1945, during the Potsdam Conference, the
United Nations granted Italy trusteeship of Italian Somaliland, but only under close supervision and on the condition — first proposed by the Somali Youth
League (SYL) and other nascent Somali political organizations, such as Hizbia Digil Mirifle Somali (HDMS) and the Somali National League (SNL) — that Somalia
achieve independence within ten years. British Somaliland remained a protectorate of Britain until 1960.
</item 16>

<item 17>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 17>

<item 18>
Muammar Gaddafi
Increasing state control over the oil sector, the RCC began a program of nationalization, starting with the expropriation of British Petroleum's share of the
British Petroleum-N.B. Hunt Sahir Field in December 1971. In September 1973, it was announced that all foreign oil producers active in Libya were to be
nationalized. For Gaddafi, this was an important step towards socialism. It proved an economic success; while gross domestic product had been $3.8 billion in
1969, it had risen to $13.7 billion in 1974, and $24.5 billion in 1979. In turn, the Libyans' standard of life greatly improved over the first decade of
Gaddafi's administration, and by 1979 the average per-capita income was at $8,170, up from $40 in 1951; this was above the average of many industrialized
countries like Italy and the U.K.
</item 18>

<item 19>
Muammar Gaddafi
A week after the implementation of the no-fly zone, NATO announced that it would be enforced. On 30 April a NATO airstrike killed Gaddafi's sixth son and three
of his grandsons in Tripoli, though Gaddafi and his wife were unharmed. Western officials remained divided over whether Gaddafi was a legitimate military target
under the U.N. Security Council resolution. U.S. Secretary of Defense Robert Gates said that NATO was "not targeting Gaddafi specifically" but that his
command-and-control facilities were legitimate targets—including a facility inside his sprawling Tripoli compound that was hit with airstrikes on 25 April.
</item 19>

<item 20>
Southern Europe
The Nazi regime under Adolf Hitler came to power in 1933, and along with Mussolini's Italy sought to gain control of the continent by the Second World War.
Following the Allied victory in the Second World War, Europe was divided by the Iron Curtain. The countries in Southeastern Europe were dominated by the Soviet
Union and became communist states. The major non-communist Southern European countries joined a US-led military alliance (NATO) and formed the European Economic
Community amongst themselves. The countries in the Soviet sphere of influence joined the military alliance known as the Warsaw Pact and the economic bloc called
Comecon. Yugoslavia was neutal.
</item 20>
=== END ITEM id=2f3ba263a519cf57 ===
