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

=== ITEM id=e16457a99d6ceae1 ===
Gold sentences and facts:
Sentence 0: Some reordering of the Thuringian states occurred during the German Mediatisation from 1795 to 1814, and the territory was included within the Napoleonic Confederation of the Rhine organized in 1806. The 1815 Congress of Vienna confirmed these changes and the Thuringian states' inclusion in the German Confederation; the Kingdom of Prussia also acquired some Thuringian territory and administered it within the Province of Saxony. The Thuringian duchies which became part of the German Empire in 1871 during the Prussian-led unification of Germany were Saxe-Weimar-Eisenach, Saxe-Meiningen, Saxe-Altenburg, Saxe-Coburg-Gotha, Schwarzburg-Sondershausen, Schwarzburg-Rudolstadt and the two principalities of Reuss Elder Line and Reuss Younger Line. In 1920, after World War I, these small states merged into one state, called Thuringia; only Saxe-Coburg voted to join Bavaria instead. Weimar became the new capital of Thuringia. The coat of arms of this new state was simpler than they had been previously.
  Fact 0.0: Some reordering of the Thuringian states occurred during the German Mediatisation from 1795 to 1814.
  Fact 0.1: The Thuringian territory was included within the Napoleonic Confederation of the Rhine.
  Fact 0.2: The Napoleonic Confederation of the Rhine was organized in 1806.
  Fact 0.3: The 1815 Congress of Vienna confirmed these changes.
  Fact 0.4: The 1815 Congress of Vienna confirmed the Thuringian states' inclusion in the German Confederation.
  Fact 0.5: The Kingdom of Prussia acquired some Thuringian territory.
  Fact 0.6: The Kingdom of Prussia administered that Thuringian territory within the Province of Saxony.
  Fact 0.7: The Thuringian duchies became part of the German Empire in 1871 during the Prussian-led unification of Germany.
  Fact 0.8: The Thuringian duchies that became part of the German Empire were Saxe-Weimar-Eisenach, Saxe-Meiningen, Saxe-Altenburg, Saxe-Coburg-Gotha, Schwarzburg-Sondershausen, and Schwarzburg-Rudolstadt.
  Fact 0.9: The Thuringian duchies that became part of the German Empire included the two principalities of Reuss Elder Line and Reuss Younger Line.
  Fact 0.10: In 1920, after World War I, the small Thuringian states merged into one state called Thuringia.
  Fact 0.11: Only Saxe-Coburg voted to join Bavaria instead.
  Fact 0.12: Weimar became the new capital of Thuringia.
  Fact 0.13: The coat of arms of the new state of Thuringia was simpler than the coats of arms the states had previously.
Sentence 1: Poland's nobility were also more numerous than those of all other European countries, constituting some 10–12% of the total population of historic Polish–Lithuanian Commonwealth also some 10–12% among ethnic Poles on ethnic Polish lands (part of Commonwealth), but up to 25% of all Poles worldwide (szlachta could dispose more of resources to travels and/or conquering), while in some poorer regions (e.g., Mazowsze, the area centred on Warsaw) nearly 30%. However, according to  szlachta comprised around 8% of the total population in 1791 (up from 6.6% in the 16th century), and no more than 16% of the Roman Catholic (mostly ethnically Polish) population. It should be noted, though, that Polish szlachta usually incorporated most local nobility from the areas that were absorbed by Poland–Lithuania (Ruthenian boyars, Livonian nobles, etc.) By contrast, the nobilities of other European countries, except for Spain, amounted to a mere 1–3%, however the era of sovereign rules of Polish nobility ended earlier than in other countries (excluding France) yet in 1795 (see: Partitions of Poland), since then their legitimation and future fate depended on legislature and procedures of Russian Empire, Kingdom of Prussia or Habsburg Monarchy. Gradually their privileges were under further limitations to be completely dissolved by March Constitution of Poland in 1921.
  Fact 1.0: Poland's nobility were more numerous than those of all other European countries.
  Fact 1.1: Poland's nobility constituted some 10–12% of the total population of the historic Polish–Lithuanian Commonwealth.
  Fact 1.2: Poland's nobility constituted some 10–12% among ethnic Poles on ethnic Polish lands (part of the Commonwealth).
  Fact 1.3: Poland's nobility constituted up to 25% of all Poles worldwide.
  Fact 1.4: Szlachta could dispose of more resources for travel and/or conquest.
  Fact 1.5: In some poorer regions, such as Mazowsze (the area centred on Warsaw), nobles made up nearly 30% of the population.
  Fact 1.6: Szlachta comprised around 8% of the total population in 1791.
  Fact 1.7: Szlachta's share of the total population was up from 6.6% in the 16th century.
  Fact 1.8: Szlachta comprised no more than 16% of the Roman Catholic (mostly ethnically Polish) population.
  Fact 1.9: Polish szlachta usually incorporated most local nobility from the areas absorbed by Poland–Lithuania, such as Ruthenian boyars and Livonian nobles.
  Fact 1.10: The nobilities of other European countries, except for Spain, amounted to a mere 1–3%.
  Fact 1.11: The era of sovereign rule of the Polish nobility ended in 1795 (see Partitions of Poland), earlier than in other countries (excluding France).
  Fact 1.12: Since 1795, the legitimation and future fate of Polish nobility depended on the legislation and procedures of the Russian Empire, the Kingdom of Prussia, or the Habsburg Monarchy.
  Fact 1.13: The privileges of Polish nobility were gradually further limited.
  Fact 1.14: The privileges of Polish nobility were completely dissolved by the March Constitution of Poland in 1921.
Sentence 2: The Russian Empire's role in the American Revolutionary War was part of a global conflict of colonial supremacy between the Thirteen Colonies and the Kingdom of Great Britain. Prior to the onset of the war, the Russian Empire had already begun exploration along North America's west coast; and, the year following the combat's conclusion, the Eurasian empire established its first colony in Alaska. Although the Russian Empire did not directly send troops or supplies to the colonies or British Empire during the war, it responded to the Declaration of Independence, played a role in international diplomacy, and contributed to the lasting legacy of the American Revolution abroad.
  Fact 2.0: The Russian Empire's role in the American Revolutionary War was part of a global conflict of colonial supremacy between the Thirteen Colonies and the Kingdom of Great Britain.
  Fact 2.1: Prior to the onset of the war, the Russian Empire had already begun exploration along North America's west coast.
  Fact 2.2: In the year following the war's conclusion, the Russian Empire established its first colony in Alaska.
  Fact 2.3: The Russian Empire did not directly send troops or supplies to the colonies or the British Empire during the war.
  Fact 2.4: The Russian Empire responded to the Declaration of Independence.
  Fact 2.5: The Russian Empire played a role in international diplomacy.
  Fact 2.6: The Russian Empire contributed to the lasting legacy of the American Revolution abroad.

Retrieved items:
<item 1>
States of Germany
The debate on a new delimitation of the German territory started in 1919 as part of discussions about the new constitution. Hugo Preuss, the father of the
Weimar Constitution, drafted a plan to divide the German Reich into 14 roughly equal-sized states. His proposal was turned down due to opposition of the states
and concerns of the government. Article 18 of the constitution enabled a new delimitation of the German territory but set high hurdles: Three fifth of the votes
handed in, and at least the majority of the population are necessary to decide on the alteration of territory. In fact, until 1933 there were only four changes
in the configuration of the German states: The 7 Thuringian states were merged in 1920, whereby Coburg opted for Bavaria, Pyrmont joined Prussia in 1922, and
Waldeck did so in 1929. Any later plans to break up the dominating Prussia into smaller states failed because political circumstances were not favorable to
state reforms.
</item 1>

<item 2>
Warsaw Pact
On 25 February 1991, the Warsaw Pact was declared disbanded at a meeting of defense and foreign ministers from remaining Pact countries meeting in Hungary. On 1
July 1991, in Prague, the Czechoslovak President Václav Havel formally ended the 1955 Warsaw Treaty Organization of Friendship, Cooperation, and Mutual
Assistance and so disestablished the Warsaw Treaty after 36 years of military alliance with the USSR. In fact, the treaty was de facto disbanded in December
1989 during the violent revolution in Romania, which toppled the communist government, without military intervention form other member states. The USSR
disestablished itself in December 1991.
</item 2>

<item 3>
Dutch Republic
In the Union of Utrecht of 20 January 1579, Holland and Zeeland were granted the right to accept only one religion (in practice, Calvinism). Every other
province had the freedom to regulate the religious question as it wished, although the Union stated every person should be free in the choice of personal
religion and that no person should be prosecuted based on religious choice. William of Orange had been a strong supporter of public and personal freedom of
religion and hoped to unite Protestants and Catholics in the new union, and, for him, the Union was a defeat. In practice, Catholic services in all provinces
were quickly forbidden, and the Reformed Church became the "public" or "privileged" church in the Republic.
</item 3>

<item 4>
Electorate of Baden
The Electorate of Baden was a State of the Holy Roman Empire from 1803 to 1806. In 1803, Napoleon bestowed the office of Prince-elector to Charles Frederick.
This only lasted until 1806, when Francis II dissolved the Empire. When the Holy Roman Empire dissolved, Baden achieved sovereignty, and Charles Frederick
became Grand Duke.
</item 4>

<item 5>
Szlachta
Prior to the Reformation, the Polish nobility were mostly either Roman Catholic or Orthodox with a small group of Muslims. Many families, however, soon adopted
the Reformed faiths. After the Counter-Reformation, when the Roman Catholic Church regained power in Poland, the nobility became almost exclusively Catholic,
despite the fact that Roman Catholicism was not the majority religion in Commonwealth (the Catholic and Orthodox churches each accounted for some 40% of all
citizens population, with the remaining 20% being Jews or members of Protestant denominations). In the 18th century, many followers of Jacob Frank joined the
ranks of Jewish-descended Polish gentry. Although Jewish religion wasn't usually a pretext to block or deprive of noble status, some laws favoured religious
conversion from Judaism to Christianity (see: Neophyte) by rewarding it with ennoblement.
</item 5>

<item 6>
Szlachta
On 3 May 1505 King Alexander I Jagiellon granted the Act of "Nihil novi nisi commune consensu" (Latin: "I accept nothing new except by common consent"). This
forbade the king to pass any new law without the consent of the representatives of the nobility, in Sejm and Senat assembled, and thus greatly strengthened the
nobility's political position. Basically, this act transferred legislative power from the king to the Sejm. This date commonly marks the beginning of the First
Rzeczpospolita, the period of a szlachta-run "Commonwealth".
</item 6>

<item 7>
East Prussia
After the expulsion of the German population ethnic Russians, Belarusians, and Ukrainians were settled in the northern part. In the Soviet part of the region, a
policy of eliminating all remnants of German history was pursued. All German place names were replaced by new Russian names. The exclave was a military zone,
which was closed to foreigners; Soviet citizens could only enter with special permission. In 1967 the remnants of Königsberg Castle were demolished on the
orders of Leonid Brezhnev to make way for a new "House of the Soviets".
</item 7>

<item 8>
Monarchy of the United Kingdom
In 1714, Queen Anne was succeeded by her second cousin, and Sophia's son, George I, Elector of Hanover, who consolidated his position by defeating Jacobite
rebellions in 1715 and 1719. The new monarch was less active in government than many of his British predecessors, but retained control over his German kingdoms,
with which Britain was now in personal union. Power shifted towards George's ministers, especially to Sir Robert Walpole, who is often considered the first
British prime minister, although the title was not then in use. The next monarch, George II, witnessed the final end of the Jacobite threat in 1746, when the
Catholic Stuarts were completely defeated. During the long reign of his grandson, George III, Britain's American colonies were lost, the former colonies having
formed the United States of America, but British influence elsewhere in the world continued to grow, and the United Kingdom of Great Britain and Ireland was
created by the Acts of Union 1800.
</item 8>

<item 9>
Szlachta
There were a number of avenues to upward social mobility and the achievement of nobility. Poland's nobility was not a rigidly exclusive, closed class. Many
low-born individuals, including townsfolk, peasants and Jews, could and did rise to official ennoblement in Polish society. Each szlachcic had enormous
influence over the country's politics, in some ways even greater than that enjoyed by the citizens of modern democratic countries. Between 1652 and 1791, any
nobleman could nullify all the proceedings of a given sejm (Commonwealth parliament) or sejmik (Commonwealth local parliament) by exercising his individual
right of liberum veto (Latin for "I do not allow"), except in the case of a confederated sejm or confederated sejmik.
</item 9>

<item 10>
Szlachta
During the Partitions of Poland from 1772 to 1795, its members began to lose these legal privileges and social status. From that point until 1918, the legal
status of the nobility was essentially dependent upon the policies of the three partitioning powers: the Russian Empire, the Kingdom of Prussia, and the
Habsburg Monarchy. The legal privileges of the szlachta were legally abolished in the Second Polish Republic by the March Constitution of 1921.
</item 10>

<item 11>
Molotov–Ribbentrop Pact
Of the territories of Poland annexed by the Soviet Union between 1939 and 1940, the region around Białystok and a minor part of Galicia east of the San river
around Przemyśl were returned to the Polish state at the end of World War II. Of all other territories annexed by the USSR in 1939–40, the ones detached from
Finland (Karelia, Petsamo), Estonia (Ingrian area and Petseri County) and Latvia (Abrene) remained part of the Russian Federation, the successor state of the
Soviet Union, after 1991. Northern Bukovina, Southern Bessarabia and Hertza remain part of Ukraine.
</item 11>

<item 12>
1939 German ultimatum to Lithuania
Klaipėda (German: Memel), an important seaport in East Prussia, was detached from Germany by Article 28 of the Treaty of Versailles and was governed by the
Allies according to Article 99. France assumed administration of the region while Lithuania continued to lobby for its control, claiming that it should belong
to Lithuania as it had a significant Lithuanian population (see Lithuania Minor) and was that country's only access to the Baltic Sea. Poland also laid claim to
the territory. As the Allies were hesitant to make a decision and it seemed that the region would remain a free state much like the Free City of Danzig,
Lithuania took the initiative and organized the Klaipėda Revolt in January 1923. Soviet Russia and Germany supported the action. The region, as an autonomous
territory with its own parliament (Klaipėda Parliament), was attached to Lithuania. The region covered about 2,400 km² and had a population of approximately
140,000.During the 1920s, Lithuania and Germany maintained a relatively normal relationship as they were united by anti-Polish sentiment.
</item 12>

<item 13>
Germans
In 1866, the feud between Austria and Prussia finally came to a head. There were several reasons behind this war. As German nationalism grew strongly inside the
German Confederation and neither could decide on how Germany was going to be unified into a nation-state. The Austrians favoured the Greater Germany unification
but were not willing to give up any of the non-German-speaking land inside of the Austrian Empire and take second place to Prussia. The Prussians however wanted
to unify Germany as Little Germany primarily by the Kingdom of Prussia, whilst excluding Austria. In the final battle of the German war (Battle of Königgrätz)
the Prussians successfully defeated the Austrians and succeeded in creating the North German Confederation.
</item 13>

<item 14>
States of Germany
Federalism has a long tradition in German history. The Holy Roman Empire comprised many petty states numbering more than 300 around 1796. The number of
territories was greatly reduced during the Napoleonic Wars (1796–1814). After the Congress of Vienna (1815), 39 states formed the German Confederation. The
Confederation was dissolved after the Austro-Prussian War and replaced by a North German Federation under Prussian hegemony; this war left Prussia dominant in
Germany, and German nationalism would compel the remaining independent states to ally with Prussia in the Franco-Prussian War of 1870–71, and then to accede to
the crowning of King Wilhelm of Prussia as German Emperor. The new German Empire included 25 states (three of them, Hanseatic cities) and the imperial territory
of Alsace-Lorraine. The empire was dominated by Prussia, which controlled 65% of the territory and 62% of the population. After the territorial losses of the
Treaty of Versailles, the remaining states continued as republics of a new German federation.
</item 14>

<item 15>
States of Germany
These states were gradually de facto abolished and reduced to provinces under the Nazi regime via the Gleichschaltung process, as the states administratively
were largely superseded by the Nazi Gau system.
</item 15>

<item 16>
Late Middle Ages
Bohemia prospered in the 14th century, and the Golden Bull of 1356 made the king of Bohemia first among the imperial electors, but the Hussite revolution threw
the country into crisis. The Holy Roman Empire passed to the Habsburgs in 1438, where it remained until its dissolution in 1806. Yet in spite of the extensive
territories held by the Habsburgs, the Empire itself remained fragmented, and much real power and influence lay with the individual principalities. In addition,
financial institutions, such as the Hanseatic League and the Fugger family, held great power, on both economic and a political levels.
</item 16>

<item 17>
Szlachta
The Polish nobility enjoyed many rights that were not available to the noble classes of other countries and, typically, each new monarch conceded them further
privileges. Those privileges became the basis of the Golden Liberty in the Polish–Lithuanian Commonwealth. Despite having a king, Poland was called the
nobility's Commonwealth because the king was elected by all interested members of hereditary nobility and Poland was considered to be the property of this
class, not of the king or the ruling dynasty. This state of affairs grew up in part because of the extinction of the male-line descendants of the old royal
dynasty (first the Piasts, then the Jagiellons), and the selection by the nobility of the Polish king from among the dynasty's female-line descendants.
</item 17>

<item 18>
Napoleon
The settlements at Tilsit gave Napoleon time to organize his empire. One of his major objectives became enforcing the Continental System against the British. He
decided to focus his attention on the Kingdom of Portugal, which consistently violated his trade prohibitions. After defeat in the War of the Oranges in 1801,
Portugal adopted a double-sided policy. At first, John VI agreed to close his ports to British trade. The situation changed dramatically after the
Franco-Spanish defeat at Trafalgar; John grew bolder and officially resumed diplomatic and trade relations with Britain.
</item 18>

<item 19>
History of Germany during World War I
During World War I, the German Empire was one of the Central Powers that lost the war. It began participation in the conflict after the declaration of war
against Serbia by its ally, Austria - Hungary. German forces fought the Allies on both the eastern and western fronts, although German territory itself remained
relatively safe from widespread invasion for most of the war, except for a brief period in 1914 when East Prussia was invaded. A tight blockade imposed by the
Royal Navy caused severe food shortages in the cities, especially in the winter of 1916 -- 17, known as the Turnip Winter. At the end of the war, Germany's
defeat and widespread popular discontent triggered the German Revolution of 1918 -- 19 which overthrew the monarchy and established the Weimar Republic.
</item 19>

<item 20>
Dissolution of Czechoslovakia
The Dissolution of Czechoslovakia (Czech: Rozdělení Československa, Slovak: Rozdelenie Česko - Slovenska), which took effect on 1 January 1993, was an event
that saw the self - determined split of the federal state of Czechoslovakia into the Czech Republic and Slovakia, entities that had arisen before as the Czech
Socialist Republic and the Slovak Socialist Republic in 1969 within the framework of Czechoslovak federalisation.
</item 20>

<item 21>
Germans
In 1870, after France attacked Prussia, Prussia and its new allies in Southern Germany (among them Bavaria) were victorious in the Franco-Prussian War. It
created the German Empire in 1871 as a German nation-state, effectively excluding the multi-ethnic Austrian Habsburg monarchy and Liechtenstein. Integrating the
Austrians nevertheless remained a strong desire for many people of Germany and Austria, especially among the liberals, the social democrats and also the
Catholics who were a minority within the Protestant Germany.
</item 21>

<item 22>
Northern Seven Years' War
Later that summer, the Russians invaded Memel with 75,000 troops. Memel had one of the strongest fortresses in Prussia. However, after five days of artillery
bombardment the Russian army was able to storm it. The Russians then used Memel as a base to invade East Prussia and defeated a smaller Prussian force in the
fiercely contested Battle of Gross-Jägersdorf on 30 August 1757. However, it was not yet able to take Königsberg and retreated soon afterward. Still, it was a
new threat to Prussia. Not only was Frederick forced to break off his invasion of Bohemia, he was now forced to withdraw further into Prussian-controlled
territory. His defeats on the battlefield brought still more opportunist nations into the war. Sweden declared war on Prussia and invaded Pomerania with 17,000
men. Sweden felt this small army was all that was needed to occupy Pomerania and felt the Swedish army would not need to engage with the Prussians because the
Prussians were occupied on so many other fronts.
</item 22>

<item 23>
Germans
By the 1860s the Kingdom of Prussia and the Austrian Empire were the two most powerful nations dominated by German-speaking elites. Both sought to expand their
influence and territory. The Austrian Empire – like the Holy Roman Empire – was a multi-ethnic state, but German-speaking people there did not have an absolute
numerical majority; the creation of the Austro-Hungarian Empire was one result of the growing nationalism of other ethnicities especially the Hungarians.
Prussia under Otto von Bismarck would ride on the coat-tails of nationalism to unite all of modern-day Germany. The German Empire ("Second Reich") was created
in 1871 following the proclamation of Wilhelm I as head of a union of German-speaking states, while disregarding millions of its non-German subjects who desired
self-determination from German rule.
</item 23>

<item 24>
Glorious Revolution
The Revolution permanently ended any chance of Catholicism becoming re-established in England. For British Catholics its effects were disastrous both socially
and politically: Catholics were denied the right to vote and sit in the Westminster Parliament for over a century; they were also denied commissions in the
army, and the monarch was forbidden to be Catholic or to marry a Catholic, this latter prohibition remaining in force until 2015. The Revolution led to limited
tolerance for Nonconformist Protestants, although it would be some time before they had full political rights. It has been argued, mainly by Whig historians,
that James's overthrow began modern English parliamentary democracy: the Bill of Rights 1689 has become one of the most important documents in the political
history of Britain and never since has the monarch held absolute power.
</item 24>

<item 25>
Szlachta
By contrast, the nobilities of other European countries, except for Spain, amounted to a mere 1–3%, however the era of sovereign rules of Polish nobility ended
earlier than in other countries (excluding France) yet in 1795 (see: Partitions of Poland), since then their legitimation and future fate depended on
legislature and procedures of Russian Empire, Kingdom of Prussia or Habsburg Monarchy. Gradually their privileges were under further limitations to be
completely dissolved by March Constitution of Poland in 1921.
</item 25>

<item 26>
Szlachta
Poland's nobility were also more numerous than those of all other European countries, constituting some 10–12% of the total population of historic
Polish–Lithuanian Commonwealth also some 10–12% among ethnic Poles on ethnic Polish lands (part of Commonwealth), but up to 25% of all Poles worldwide (szlachta
could dispose more of resources to travels and/or conquering), while in some poorer regions (e.g., Mazowsze, the area centred on Warsaw) nearly 30%. However,
according to  szlachta comprised around 8% of the total population in 1791 (up from 6.6% in the 16th century), and no more than 16% of the Roman Catholic
(mostly ethnically Polish) population. It should be noted, though, that Polish szlachta usually incorporated most local nobility from the areas that were
absorbed by Poland–Lithuania (Ruthenian boyars, Livonian nobles, etc.)
</item 26>

<item 27>
Germans
Pan-Germanism's origins began in the early 19th century following the Napoleonic Wars. The wars launched a new movement that was born in France itself during
the French Revolution. Nationalism during the 19th century threatened the old aristocratic regimes. Many ethnic groups of Central and Eastern Europe had been
divided for centuries, ruled over by the old Monarchies of the Romanovs and the Habsburgs. Germans, for the most part, had been a loose and disunited people
since the Reformation when the Holy Roman Empire was shattered into a patchwork of states. The new German nationalists, mostly young reformers such as Johann
Tillmann of East Prussia, sought to unite all the German-speaking and ethnic-German (Volksdeutsche) people.
</item 27>

<item 28>
Huguenots
Frederick William, Elector of Brandenburg, invited Huguenots to settle in his realms, and a number of their descendants rose to positions of prominence in
Prussia. Several prominent German military, cultural, and political figures were ethnic Huguenot, including poet Theodor Fontane, General Hermann von François,
the hero of the First World War Battle of Tannenberg, Luftwaffe General and fighter ace Adolf Galland, Luftwaffe flying ace Hans-Joachim Marseille, and famed
U-boat captain Lothar von Arnauld de la Perière. The last Prime Minister of the (East) German Democratic Republic, Lothar de Maizière, is also a descendant of a
Huguenot family, as is the German Federal Minister of the Interior, Thomas de Maizière.
</item 28>

<item 29>
Kingdom of Bohemia
After the dissolution of the Holy Roman Empire in 1806, the territory became part of the Habsburg Austrian Empire, and subsequently the Austro-Hungarian Empire
from 1867. Bohemia retained its name and formal status as a separate Kingdom of Bohemia until 1918, known as a crown land within the Austro-Hungarian Empire,
and its capital Prague was one of the empire's leading cities. The Czech language (called the Bohemian language in English usage until the 19th century) was the
main language of the Diet and the nobility until 1627 (after the Bohemian Revolt was suppressed). German was then formally made equal with Czech and eventually
prevailed as the language of the Diet until the Czech National Revival in the 19th century. German was also widely used as the language of administration in
many towns after the return of Germans immigrated and populated some areas of the country in the 13th century after the Migration Period. The royal court used
the Czech, Latin, and German languages, depending on the ruler and period.
</item 29>

<item 30>
Lordship of Frisia
When the Batavian Republic was created in 1795, the Lordship of Frisia was abolished as a relic of the Ancien Régime.
</item 30>

<item 31>
Modern history
The Franco-Prussian War was a conflict between France and Prussia, while Prussia was backed up by the North German Confederation, of which it was a member, and
the South German states of Baden, Württemberg and Bavaria. The complete Prussian and German victory brought about the final unification of Germany under King
Wilhelm I of Prussia. It also marked the downfall of Napoleon III and the end of the Second French Empire, which was replaced by the Third Republic. As part of
the settlement, almost all of the territory of Alsace-Lorraine was taken by Prussia to become a part of Germany, which it would retain until the end of World
War I.
</item 31>

<item 32>
Glorious Revolution
The Glorious Revolution, also called the Revolution of 1688, was the overthrow of King James II of England (James VII of Scotland) by a union of English
Parliamentarians with the Dutch stadtholder William III, Prince of Orange. William's successful invasion of England with a Dutch fleet and army led to his
ascension to the throne as William III of England jointly with his wife, Mary II, James's daughter, after the Declaration of Right, leading to the Bill of
Rights 1689.
</item 32>

<item 33>
Claus von Stauffenberg
The ancestral castle of the nobility was the last part of the title, which was Schenk Graf von Stauffenberg and used as part of the name. The Stauffenberg
family is one of the oldest and most distinguished aristocratic Catholic families of southern Germany. Among his maternal Protestant ancestors were several
famous Prussians, including Field Marshal August von Gneisenau.On 11 November 1919, a new constitutional law, as part of the Weimar Republic, abolished the
privileges of nobility. Article 109 also stated, "Legal privileges or disadvantages based on birth or social standing are to be abolished. Noble titles form
part of the name only; noble titles may not be granted any more."
</item 33>

<item 34>
Szlachta
The Polish nobility differed in many respects from the nobility of other countries. The most important difference was that, while in most European countries the
nobility lost power as the ruler strove for absolute monarchy, in Poland the reverse process occurred: the nobility actually gained power at the expense of the
king, and the political system evolved into an oligarchy.
</item 34>

<item 35>
Szlachta
The sovereignty of szlachta was ended in 1795 by Partitions of Poland, and until 1918 their legal status was dependent on policies of the Russian Empire, the
Kingdom of Prussia or the Habsburg Monarchy.
</item 35>

<item 36>
Dutch Republic
The Republic of the United Provinces lasted until a series of republican revolutions in 1783–1795 created the Batavian Republic. During this period, republican
forces took several major cities of the Netherlands. After initially fleeing, the monarchist forces came back with British, Austrian, and Prussian troops and
retook the Netherlands. The republican forces fled to France, but then successfully re-invaded alongside the army of the French republic. After the French
Republic became the French Empire under Napoleon, the Batavian Republic was replaced by the Napoleonic Kingdom of Holland.
</item 36>

<item 37>
German revolutions of 1848–49
In 1848, Austria was the predominant German state. It was considered the successor to the Holy Roman Empire, which had been dissolved by Napoleon in 1806, and
was not resurrected by the Congress of Vienna in 1815.  German Austrian chancellor Klemens von Metternich had dominated Austrian politics from 1815 until 1848.
</item 37>

<item 38>
American Revolution
Tensions erupted into battle between Patriot militia and British regulars when the British attempted to capture and destroy Colonial military supplies at
Lexington and Concord in April 1775. The conflict then developed into a global war, during which the Patriots (and later their French, Spanish, and Dutch
allies) fought the British and Loyalists in what became known as the American Revolutionary War (1775 -- 83). Each of the thirteen colonies formed a Provincial
Congress that assumed power from the old colonial governments and suppressed Loyalism, and from there they built a Continental Army under the leadership of
General George Washington. The Continental Congress determined King George's rule to be tyrannical and infringing the colonists' rights as Englishmen, and they
declared the colonies free and independent states on July 2, 1776. The Patriot leadership professed the political philosophies of liberalism and republicanism
to reject monarchy and aristocracy, and they proclaimed that all men are created equal.
</item 38>

<item 39>
Czech Republic
Czechoslovakia remained the only democracy in this part of Europe in the interwar period. However, the Czech part of Czechoslovakia was occupied by Germany in
World War II, while the Slovak region became the Slovak Republic; Czechoslovakia was liberated in 1945 by the armies of the Soviet Union and the United States.
The Czech country lost the majority of its German - speaking inhabitants after they were expelled following the war. The Communist Party of Czechoslovakia won
the 1946 elections and after the 1948 coup d'état, Czechoslovakia became a one - party communist state under Soviet influence. In 1968, increasing
dissatisfaction with the regime culminated in a reform movement known as the Prague Spring, which ended in a Soviet - led invasion. Czechoslovakia remained
occupied until the 1989 Velvet Revolution, when the communist regime collapsed and market economy was reintroduced. On 1 January 1993, Czechoslovakia peacefully
dissolved, with its constituent states becoming the independent states of the Czech Republic and Slovakia. The Czech Republic joined NATO in 1999 and the EU in
2004.
</item 39>

<item 40>
American Indian Wars
When the British made peace with the Americans in the Treaty of Paris (1783), they ceded a vast amount of Native American territory (without the consent of the
indigenous peoples) to the United States. The United States treated the Native Americans who had fought with the British as enemy allies, a conquered people who
had lost their land. The federal government of the United States was eager to expand, and the national government did so by purchasing Native American land in
treaties and through warfare.
</item 40>

<item 41>
Warsaw
Warsaw remained the capital of the Polish–Lithuanian Commonwealth until 1796, when it was annexed by the Kingdom of Prussia to become the capital of the
province of South Prussia. Liberated by Napoleon's army in 1806, Warsaw was made the capital of the newly created Duchy of Warsaw. Following the Congress of
Vienna of 1815, Warsaw became the centre of the Congress Poland, a constitutional monarchy under a personal union with Imperial Russia. The Royal University of
Warsaw was established in 1816.
</item 41>

<item 42>
Battle of Domstadtl
The Battle of Domstadtl, also spelled Domstadt, Czech Domašov, was a battle between Habsburg Monarchy and Kingdom of Prussia at a Moravian village Domašov nad
Bystřicí during the Third Silesian War (part of the Seven Years' War) on 30 June 1758, preceded by a minor clash at Guntramovice (Gundersdorf) on 28 June.
Austrians under the command of Major General Ernst Gideon von Laudon and Major General Joseph von Siskovits attacked and destroyed a supply convoy bound for the
Prussian army besieging Olomouc (Olmütz). The Austrian victory saved the city and the Prussian King Frederick the Great was forced to leave Moravia.
</item 42>

<item 43>
American Revolutionary War
Date April 19, 1775 -- September 3, 1783 (8 years, 4 months and 15 days) Ratification effective: May 12, 1784 (9 years and 23 days) Location Eastern North
America, Caribbean Sea, Indian subcontinent, Africa, the Atlantic Ocean, and the Indian Ocean Result Allied victory: Peace of Paris British recognition of
American independence End of the First British Empire British retention of Canada and Gibraltar Territorial changes Great Britain cedes to the United States the
area east of the Mississippi River and south of the Great Lakes and St. Lawrence River Great Britain cedes East Florida, West Florida, and Menorca to Spain
Great Britain cedes Tobago and Senegal to France Dutch Republic cedes Negapatnam to Great Britain
</item 43>

<item 44>
Dissolution of the Soviet Union
The six Warsaw Pact countries of Eastern Europe, while nominally independent, were widely recognized in the international community as the Soviet satellite
states. All had been occupied by the Soviet Red Army in 1945, had Soviet-style socialist states imposed upon them, and had very restricted freedom of action in
either domestic or international affairs. Any moves towards real independence were suppressed by military force – in the Hungarian Revolution of 1956 and the
Prague Spring in 1968. Gorbachev abandoned the oppressive and expensive Brezhnev Doctrine, which mandated intervention in the Warsaw Pact states, in favor of
non-intervention in the internal affairs of allies – jokingly termed the Sinatra Doctrine in a reference to the Frank Sinatra song "My Way".
</item 44>

<item 45>
Ukraine
Following the Invasion of Poland in September 1939, German and Soviet troops divided the territory of Poland. Thus, Eastern Galicia and Volhynia with their
Ukrainian population became part of Ukraine. For the first time in history, the nation was united.In 1940, the Soviets annexed Bessarabia and northern Bukovina.
The Ukrainian SSR incorporated the northern and southern districts of Bessarabia, northern Bukovina, and the Hertsa region. But it ceded the western part of the
Moldavian Autonomous Soviet Socialist Republic to the newly created Moldavian Soviet Socialist Republic. These territorial gains of the USSR were
internationally recognized by the Paris peace treaties of 1947.
</item 45>

<item 46>
American Revolution
The American Revolution was a colonial revolt that took place between 1765 and 1783. The American Patriots in the Thirteen Colonies won independence from Great
Britain, becoming the United States of America. They defeated the British in the American Revolutionary War in alliance with France and others.
</item 46>

<item 47>
Thuringia
Some reordering of the Thuringian states occurred during the German Mediatisation from 1795 to 1814, and the territory was included within the Napoleonic
Confederation of the Rhine organized in 1806. The 1815 Congress of Vienna confirmed these changes and the Thuringian states' inclusion in the German
Confederation; the Kingdom of Prussia also acquired some Thuringian territory and administered it within the Province of Saxony. The Thuringian duchies which
became part of the German Empire in 1871 during the Prussian-led unification of Germany were Saxe-Weimar-Eisenach, Saxe-Meiningen, Saxe-Altenburg,
Saxe-Coburg-Gotha, Schwarzburg-Sondershausen, Schwarzburg-Rudolstadt and the two principalities of Reuss Elder Line and Reuss Younger Line. In 1920, after World
War I, these small states merged into one state, called Thuringia; only Saxe-Coburg voted to join Bavaria instead. Weimar became the new capital of Thuringia.
The coat of arms of this new state was simpler than they had been previously.
</item 47>

<item 48>
Kingdom of Hungary
The Kingdom of Hungary was a monarchy in Central Europe that existed from the Middle Ages into the 20th century (1000–1946 with the exception of 1918–1920). The
Principality of Hungary emerged as a Christian kingdom upon the coronation of the first king Stephen I at Esztergom around the year 1000; his family (the Árpád
dynasty) led the monarchy for 300 years. By the 12th century, the kingdom became a European middle power within the Western world.
</item 48>

<item 49>
East Prussia
Because the duchy was outside of the core Holy Roman Empire, the prince-electors of Brandenburg were able to proclaim themselves King of Prussia beginning in
1701. After the annexation of most of western Royal Prussia in the First Partition of the Polish-Lithuanian Commonwealth in 1772, eastern (ducal) Prussia was
connected by land with the rest of the Prussian state and was reorganized as a province the following year (1773). Between 1829 and 1878, the Province of East
Prussia was joined with West Prussia to form the Province of Prussia.
</item 49>

<item 50>
Szlachta
About that time the "executionist movement" (Polish: "egzekucja praw"--"execution of the laws") began to take form. Its members would seek to curb the power of
the magnates at the Sejm and to strengthen the power of king and country. In 1562 at the Sejm in Piotrków they would force the magnates to return many leased
crown lands to the king, and the king to create a standing army (wojsko kwarciane). One of the most famous members of this movement was Jan Zamoyski. After his
death in 1605, the movement lost its political force.
</item 50>
=== END ITEM id=e16457a99d6ceae1 ===

=== ITEM id=0dfb3815752b0800 ===
Gold sentences and facts:
Sentence 0: Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
  Fact 0.0: Some buyers lamented the small size of the first Japanese compacts.
  Fact 0.1: Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810.
  Fact 0.2: The larger cars added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking.
  Fact 0.3: The larger cars added these amenities without increasing the price of the vehicle.
  Fact 0.4: A decade after the 1973 oil crisis, Honda, Toyota and Nissan were affected by the 1981 voluntary export restraints.
  Fact 0.5: Honda, Toyota and Nissan opened US assembly plants after the 1973 oil crisis.
  Fact 0.6: Honda, Toyota and Nissan established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
Sentence 1: A facelift was designed through late 2010 and patented on 7 January 2011 under design registration number 001845801 - 0004. The facelift was unveiled at the March 2012 Geneva Motor Show with new wheels, interior colors, new head and tail lamps and new grilles. New LED running lights were introduced as well. The F Sport was introduced, with a honeycomb grille, 8 - speed automatic transmission, and a unique sporty interior. In the US, the new model uses the Lexus Enform telematics system, which includes the Safety Connect SOS system and Shazam tagging. Sales began worldwide in April 2012 for the RX 350 and RX 450h, with sales for the F - Sport variants starting in July of the same year.
  Fact 1.0: A facelift was designed through late 2010.
  Fact 1.1: The facelift was patented on 7 January 2011 under design registration number 001845801 - 0004.
  Fact 1.2: The facelift was unveiled at the March 2012 Geneva Motor Show.
  Fact 1.3: The facelift included new wheels, interior colors, new head and tail lamps and new grilles.
  Fact 1.4: The facelift introduced new LED running lights.
  Fact 1.5: The F Sport was introduced, with a honeycomb grille, 8-speed automatic transmission, and a unique sporty interior.
  Fact 1.6: In the US, the new model uses the Lexus Enform telematics system.
  Fact 1.7: The Lexus Enform telematics system in the US includes the Safety Connect SOS system and Shazam tagging.
  Fact 1.8: Sales began worldwide in April 2012 for the RX 350 and RX 450h.
  Fact 1.9: Sales of the F Sport variants started in July 2012.
Sentence 2: Watanabe, who earned a degree in economics from Tokyo's Keio University, joined Toyota upon graduating from that university in 1964.
  Fact 2.0: Watanabe earned a degree in economics from Tokyo's Keio University.
  Fact 2.1: Watanabe joined Toyota upon graduating from Keio University in 1964.

Retrieved items:
<item 1>
Acura RL
The Acura RL is a mid-sized / executive luxury car that was manufactured by the Acura division of Honda for the 1996–2012 model years over two generations. The
RL was the flagship of the marque, having succeeded the Acura Legend, and was replaced in 2013 by the Acura RLX. All models of the Legend, RL and RLX lines have
been adapted from the Japanese domestic market Honda Legend. The model name "RL" is an abbreviation for "Refined Luxury."
</item 1>

<item 2>
Acura RLX
The Acura RLX is a full-size luxury sedan manufactured by Honda and sold under their Acura division, released in 2013. Succeeding the Acura RL, the RLX offers
two versions, a front-wheel drive base model equipped with Acura's Precision All-Wheel Steer (P-AWS) four-wheel steering system, and a hybrid variant featuring
SH-AWD that serves as Acura's flagship. The JDM version, the Honda Legend, is only offered with the SH-AWD powertrain.
</item 2>

<item 3>
Infiniti J30
The Infiniti J30, or Nissan Leopard J Ferie in Japan, was a rear wheel drive luxury car. The J30 went into production on April 7, 1992 as a 1993 model to
replace the M30 (which was a coupe), and was launched in the United States after its competitor, the Lexus GS. The car was designed to slot between the smaller
G20 and the larger Q45, as Infiniti's first mid-size sedan to compete directly with the Acura Legend. Also, it was fairly small but featured rounded styling
uncharacteristic of the crowded executive car class, that is now reminiscent of a four-door coupé. Chief designer for the J30 was Jerry Hirshberg, president of
Nissan Design International (NDI) and exterior designer Doug Wilson in 1988-1989. Design work was frozen in 1989. In a promotional video produced in 1994, it
was referred to as a "personal luxury sedan" as attempt to define it as a four-door coupé. It has the round looks of the Nissan Altima/Bluebird U13.
</item 3>

<item 4>
Infiniti Kuraza
The Infiniti Kuraza is a concept car designed by Nissan, under the Infiniti brand at the Nissan Technical Center in Atsugi, Japan, headed by product design
director Kojii Nagano. It made its world debut in Detroit, at the 2005 North American International Auto Show. The Infiniti Kuraza ultimately never made it to
production.
</item 4>

<item 5>
Nissan Rogue
Nissan Rogue 2014 S AWD Overview Production 2013 -- present Assembly Smyrna, Tennessee, United States (Nissan USA) Designer Keisuke Otsuki Body and chassis
Platform Nissan CMF platform (CMF - CD) Related Nissan Rogue Nissan Qashqai Renault Koleos Powertrain Engine Petrol 2.0 L MR20DD 143 hp (106 kW) I4 (144 hp for
X-Trail Hybrid) 2.5 L QR25DE 170 hp (126 kW) I4 Diesel 2.0 L 177 bhp (130kW) I4) 1.6 L Y9M 130 bhp (96 kW) I4 Transmission 6 - speed manual 6 - speed automatic
CVT Dimensions Wheelbase 2,705 mm (106.5 in) Length 4,641 mm (182.7 in) Width 1,820 mm (71.65 in) Height 1,709 mm (67.3 in) Chronology Predecessor Nissan
Qashqai + 2 (7 passenger models only)
</item 5>

<item 6>
Acura MDX
The Acura MDX, or Honda MDX as known in Japan and Australia (only the first generation was imported), is a mid-size three-row luxury crossover, produced by the
Japanese automaker Honda under its Acura luxury nameplate since 2000. The alphanumeric moniker stands for "Multi-Dimensional luxury". According to Honda, the
MDX is the best-selling three-row luxury crossover of all time, with cumulative U.S. sales expected to surpass 700,000 units before the end of 2014. It has
ranked as the second-best selling luxury crossover after the Lexus RX, which offers only two rows of seats.
</item 6>

<item 7>
Lexus RX
A facelift was designed through late 2010 and patented on 7 January 2011 under design registration number 001845801 - 0004. The facelift was unveiled at the
March 2012 Geneva Motor Show with new wheels, interior colors, new head and tail lamps and new grilles. New LED running lights were introduced as well. The F
Sport was introduced, with a honeycomb grille, 8 - speed automatic transmission, and a unique sporty interior. In the US, the new model uses the Lexus Enform
telematics system, which includes the Safety Connect SOS system and Shazam tagging. Sales began worldwide in April 2012 for the RX 350 and RX 450h, with sales
for the F - Sport variants starting in July of the same year.
</item 7>

<item 8>
1973 oil crisis
Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota
Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM
radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan,
affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to
distinguish themselves from their mass-market brands.
</item 8>

<item 9>
Acura ZDX
The Acura ZDX is a mid-size luxury crossover SUV developed by Honda for its upmarket brand Acura. The car was originally scheduled to be called the Acura MSX.
The ZDX debuted at the 2009 New York International Auto Show on April 8, 2009. The vehicle was also the first to be completely designed at Acura's southern
California design studio in Torrance.
</item 9>

<item 10>
Nissan Fuga
The Nissan Fuga (Japanese: 日産・フーガ "Nissan Fūga") is a mid-size luxury sedan produced by Japanese automaker Nissan since October 2004. It is built on a wider,
stretched wheelbase version of the Nissan FM platform. After the Nissan Cima and Nissan President were discontinued in August 2010, the Fuga became Nissan's
flagship vehicle. In North America and Europe, the Fuga is sold as the second and third-generation Infiniti M (Q70 from 2014), where it has been the flagship of
the Infiniti luxury division of Nissan since 2006.
</item 10>
=== END ITEM id=0dfb3815752b0800 ===
