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

This file has 3 items.

=== ITEM id=d3143ba819575549 ===
Gold sentences and facts:
Sentence 0: Eenasul Fateh (Bengali: ঈনাসুল ফাতেহ ; born 3 April 1959), also known by his stage name Aladin, is a Bangladeshi-British cultural practitioner, magician, live artist and former international management consultant.
  Fact 0.0: Eenasul Fateh was born on 3 April 1959.
  Fact 0.1: Eenasul Fateh's Bengali name is ঈনাসুল ফাতেহ.
  Fact 0.2: Eenasul Fateh is also known by his stage name Aladin.
  Fact 0.3: Eenasul Fateh is a Bangladeshi-British cultural practitioner.
  Fact 0.4: Eenasul Fateh is a magician.
  Fact 0.5: Eenasul Fateh is a live artist.
  Fact 0.6: Eenasul Fateh is a former international management consultant.
Sentence 1: Management consulting is the practice of helping organizations to improve their performance, operating primarily through the analysis of existing organizational problems and the development of plans for improvement.
  Fact 1.0: Management consulting is the practice of helping organizations improve their performance.
  Fact 1.1: Management consulting operates primarily through the analysis of existing organizational problems.
  Fact 1.2: Management consulting operates primarily through the development of plans for improvement.

Retrieved items:
<item 1>
Lawrence A. Gordon
Lawrence A. Gordon is the EY Alumni Professor of Managerial Accounting and Information Assurance at the University of Maryland’s Robert H. Smith School of
Business.

 He is also an Affiliate Professor in the University of Maryland Institute for Advanced Computer Studies.

 Dr. Gordon earned his Ph.D. in Managerial Economics from Rensselaer Polytechnic Institute.

 An internationally known scholar in the areas of managerial accounting (often called management accounting) and cybersecurity economics, Dr. Gordon's research
focuses on such issues as economic aspects of information security (including cybersecurity or computer security), corporate performance measures, cost
management systems, and capital investments.

 He is the author of approximately 100 articles, published in such journals as The Accounting Review, ACM Transactions on Information and System Security,
Communications of the ACM, Journal of Financial and Quantitative Analysis, Journal of Computer Security, MIS Quarterly, Accounting, Organizations and Society,
and the Journal of Accounting and Public Policy.

 Dr. Gordon's current research emphasizes the importance of applying concepts from economics and managerial accounting to an information-based economy.

 Dr.
</item 1>

<item 2>
Donald Allen
Donald Merriam Allen (Iowa, 1912 – San Francisco, August 29, 2004) was an influential editor, publisher, and translator of contemporary American literature.

 He is perhaps best known for his project "The New American Poetry 1945-1960" (1960), among the several important anthologies of contemporary American
innovative writing he made available to the public.

 Allen began his working life as a Japanese translator within the US military, serving in WWII.

 After his military service, Allen became an editor at Grove Press, where he worked for sixteen years.

 He was one of the first translators of the Romanian-French Absurdist playwright Eugène Ionesco, and Allen's 1958 volume "Four Plays of Eugène Ionesco" helped
to introduce the playwright to American audiences in the 1960s.
</item 2>

<item 3>
Arabian Nights and Days
Arabian Nights and Days (1979) is a novel by Egyptian writer Naguib Mahfouz, winner of the Nobel Prize for Literature.

 The novel serves as a sequel and companion piece for "One Thousand and One Nights" and includes many of the same characters that appeared in the original work
such as Shahryar, Scheherazade, and Aladdin.
</item 3>

<item 4>
Management consulting
Management consulting is the practice of helping organizations to improve their performance, operating primarily through the analysis of existing organizational
problems and the development of plans for improvement.

 Organizations may draw upon the services of management consultants for a number of reasons, including gaining external (and presumably objective) advice and
access to the consultants' specialized expertise.
</item 4>

<item 5>
Lionel Snell
Ramsey Dukes is the current and most well-known pen name of Lionel Snell, a contemporary English magician, publisher and author on magic and philosophy.

 He has also under the pen names Lemuel Johnston.

 Angerford and Lea, Adamai Philotunus and Per Anum Ad Astra.

 His regular satirical column "The Satanist's Diary" was published in the magazine "Aquarian Arrow" during the 1980s and early 1990s under the pen name The Hon
Hugo C StJ l'Estrange and included a multitude of other pen names as contributors.
</item 5>

<item 6>
Alex Algard
Alex Algard is an Internet entrepreneur.

 He is the founder and former CEO of CarDomain, the founder and former CEO of Whitepages.com, and the founder and current CEO of Hiya.
</item 6>

<item 7>
Reynold A. Nicholson
Reynold Alleyne Nicholson, or R. A. Nicholson (18 August 1868 – 27 August 1945), was an eminent English orientalist, scholar of both Islamic literature and
Islamic mysticism and widely regarded as one of the greatest Rumi (Mevlana or Mawlana) scholars and translators in the English language.
</item 7>

<item 8>
Alan Kamil
Alan C. "Al" Kamil is an American experimental psychologist.

 He is the Director, School of Biological Sciences and George Holmes Professor of Biological Sciences and Psychology at the University of Nebraska, Lincoln.

 Kamil's work focusses on the evolution of memory and adaptive specializations of learning in many animal species, especially the Clark's nutcracker and other
birds.

 Kamil has published peer reviewed articles on both theoretical aspects of comparative psychology and animal cognition, and on empirical studies of animal
learning and memory.

 In 2013 Kamil was honoured by the Comparative Cognition Society for his contributions to the study of animal cognition.
</item 8>

<item 9>
Alan Young
Alan Young (born Angus Young; November 19, 1919 – May 19, 2016) was a British-born Canadian-American actor, voice actor, comedian and radio and television
host/personality who "TV Guide" called "The Charlie Chaplin of Television".

 He was best known for his role as naive Wilbur Post in the television comedy series "Mister Ed" (1961–1966).

 Young was also the voice of Disney's Scrooge McDuck for over thirty years, first in the Academy Award-nominated short film "Mickey's Christmas Carol" (1983)
and in various other films, TV series and video games until his death.

 During the 1940s and 1950s, he starred in his own variety/comedy sketch shows "The Alan Young Show" on radio and television, the latter gaining him two Emmy
Awards in 1951.

 He also appeared in a number of feature films, starting from 1946, including the 1960 film "The Time Machine" and from the 1980s gaining a new generation of
viewers appearing in numerous Walt Disney Productions films as both an actor and voice actor.
</item 9>

<item 10>
Eenasul Fateh
Eenasul Fateh (Bengali: ঈনাসুল ফাতেহ ; born 3 April 1959), also known by his stage name Aladin, is a Bangladeshi-British cultural practitioner, magician, live
artist and former international management consultant.
</item 10>

<item 11>
Da'ud Abu al-Fadl
Da'ud Abu al-Fadl (1161–1242) was a Karaite Jewish physician who lived in the Ayyubid Egypt in the twelfth century CE.

 He born in Cairo in 1161 and died there about 1242.

 Having studied medicine under the Jewish physician Hibat Allah ibn Jami, and under Abu al-Fafa'il ibn Naqid, he became the court physician of the sultan
al-Malik al-'Adil Abu Bakr ibn Ayyub, the brother and successor of Saladin.

 He was also chief professor at the al-Nasiri Hospital at Cairo, where he had a great many pupils, among them being the historian ibn Abi Usaibiyyah.

 The latter declared that Abu al-Fadl was the most skillful physician of the time and that his success in curing the sick was miraculous.

 Abu al-Fadl was the author of an Arabic pharmacopoeia in twelve chapters, entitled "Aḳrabadhin", and treating chiefly of antidotes.
</item 11>

<item 12>
Disney Renaissance
In the history of The Walt Disney Company, the Disney Renaissance refers to the era from 1989 to 1999 during which Walt Disney Feature Animation (renamed Walt
Disney Animation Studios in 2006) experienced a creative resurgence in producing successful animated films based on well-known stories, which restored public
and critical interest in The Walt Disney Company as a whole.

 During this era, the studio produced and released ten animated films: "The Little Mermaid" (1989), "The Rescuers Down Under" (1990), "Beauty and the Beast"
(1991), "Aladdin" (1992), "The Lion King" (1994), "Pocahontas" (1995), "The Hunchback of Notre Dame" (1996), "Hercules" (1997), "Mulan" (1998) and "Tarzan"
(1999).
</item 12>

<item 13>
Abd Allah ibn al-Fadl
Little is known of his life, apart from what can be gleaned from manuscripts of his texts.

 He was a deacon and the grandson of a bishop.

 He received an excellent education in both Arabic and Greek, having studied Arabic grammar with the famous poet Abul ʿAla Al-Maʿarri.

 Several of his works and translations were commissioned by notables from Antioch and neighbouring cities in Muslim territory.
</item 13>

<item 14>
Townsend Coleman
Townsend Putnam Coleman III (born May 28, 1954) is an American voice actor who performed in many animated series and TV commercials beginning in the early
1980s.

 Among his most notable roles are Michaelangelo from "Teenage Mutant Ninja Turtles", Wayne Gretzky on "ProStars" and the title character in "Where's Waldo?

" and the eponymous "The Tick" and he also did additional voices in "Dexter's Laboratory", "The Powerpuff Girls", "Adventure Time", "Animaniacs", "The Buzz on
Maggie", "Camp Lazlo", "CatDog", "Catscratch", "Danny Phantom", "Dave the Barbarian", "", "The Fairly OddParents", "Foster's Home for Imaginary Friends",
"Gravity Falls", "Hi Hi Puffy AmiYumi", "", "The Loud House", "The Mighty B!

", "My Life As A Teenage Robot" and "The Replacements" and he also did the voice of Knotty in "" (1992) and he also did additional voices in films "Fantasia
2000" (1999) and "Sing" (2016)
</item 14>

<item 15>
Al-Maʿarri
Abul ʿAla Al-Maʿarri (Arabic أبو العلاء المعري "Abū al-ʿAlāʾ al-Maʿarrī ", full name أبو العلاء أحمد بن عبد الله بن سليمان التنوخي المعري "Abū al-ʿAlāʾ Aḥmad
ibn ʿAbd Allāh ibn Sulaimān al-Tanūẖī al-Maʿarrī "; December 973 – May 1057) was a blind Arab philosopher, poet, and writer.

 Al-Maʿarri held and expressed an irreligious world view which was met with controversy, but in spite of it, he is regarded as one of the greatest classical
Arabic poets.
</item 15>

<item 16>
Stanley Bing
Stanley Bing is the pen name of Gil Schwartz (born May 20, 1951 in New York, NY), a business humorist and novelist.

 He has written a column for "Fortune" magazine for more than twenty years, after having spent a decade at "Esquire".

 He is the author of thirteen books including "What Would Machiavelli Do?"

 and "The Curriculum", a satirical textbook for a business school that also offers lessons on the Web.

 Schwartz is the senior executive vice president of corporate communications and Chief Communications Officer for CBS.
</item 16>

<item 17>
Allen Klein
Allen Klein (December 18, 1931 July 4, 2009) was an American businessman, music publisher, writers' representative, filmmaker and record label executive, most
noted for his tough persona and aggressive, innovative negotiation tactics, many of which established higher industry standards for compensating recording
artists.

 He founded ABKCO Music & Records Incorporated.

 Klein revolutionized the income potential of recording artists, who previously had been routinely victimized by onerous record company contracts.

 He first scored massive monetary and contractual windfalls for Buddy Knox and Jimmy Bowen, one-hit rockabillies of the late 1950s, then parlayed his early
successes into a position managing Sam Cooke, and eventually managed the Beatles and the Rolling Stones simultaneously, along with many other artists, becoming
one of the most powerful individuals in the music industry during his era.
</item 17>

<item 18>
Kenneth Anderson (British Army officer)
General Sir Kenneth Arthur Noel Anderson, (25 December 1891 – 29 April 1959) was a senior British Army officer who saw service in both World wars.

 He is mainly remembered as the commander of the British First Army during Operation Torch, the Allied invasion of North Africa.

 He had an outwardly reserved character and did not court popularity either with his superiors or with the public.

 His American superior, General Dwight D. Eisenhower, wrote that he was "blunt, at times to the point of rudeness".

 In consequence he is less well known than many of his contemporaries.

 Richard Mead wrote that "He handled a difficult campaign more competently than his critics suggest, but competence without flair was not good enough for a top
commander in 1944".
</item 18>

<item 19>
Abdal
Abdāl ("lit": substitutes, but which can also mean "generous" ["karīm"] and "noble" ["sharīf"]) is a term used in Islamic metaphysics and Islamic mysticism,
both Sunni and Shiite, to refer to a particularly important group of God's saints.

 In the tradition of Sunni Islam in particular, the concept attained an especially important position in the writings of the Sunni mystics and theologians,
whence it appears in the works of Sunni authorities as diverse as Abu Talib al-Makki (d. 956), Ali Hujwiri (d. 1072), Ibn Asakir (d. 1076), Khwaja Abdullah
Ansari (d. 1088), and Ibn Khaldun (d. 1406).
</item 19>

<item 20>
Aladdin's Eatery
Aladdin's Eatery is a chain of franchised restaurants in the American Midwest and South-East, specializing in Lebanese cuisine.

 Adapted to American tastes, the sites are fast casual restaurants that also offer take out.
</item 20>
=== END ITEM id=d3143ba819575549 ===

=== ITEM id=87787fc85752f682 ===
Gold sentences and facts:
Sentence 0: The military convention between Bulgaria and the Central Powers laid down the general plan for its campaign against the Kingdom of Serbia . It severely limited the control of the Bulgarian High Command over the Bulgarian 1st Army , which was designated part of a combined German , Bulgarian and Austro - Hungarian force commanded by Field Marshal August von Mackensen . He had recently led the German and Austro - Hungarian armies in the highly successful and victorious Gorlice -- Tarnów Offensive of the Central Powers against the Russian army on the Eastern Front . His army group was created specifically to wage war against the Serbian army in the pre-1913 borders of the country ( `` Old Serbia '' ) , to defeat it wherever it found it and to open the land route between Hungary and Bulgaria . As commander , Mackensen acted independently and received his directives only from the German High Command . However , the field marshal 's orders to his Bulgarian forces had to be relayed to the commander of the 1st Army by the Bulgarian General Staff , which left room for the latter to intervene when needed . According to the convention , the Bulgarian commander - in - chief retained full and direct control over the Bulgarian 2nd Army and its operations in Vardar Macedonia .
  Fact 0.0: The military convention between Bulgaria and the Central Powers laid down the general plan for Bulgaria's campaign against the Kingdom of Serbia.
  Fact 0.1: The military convention severely limited the control of the Bulgarian High Command over the Bulgarian 1st Army.
  Fact 0.2: The Bulgarian 1st Army was designated part of a combined German, Bulgarian and Austro-Hungarian force.
  Fact 0.3: The combined force was commanded by Field Marshal August von Mackensen.
  Fact 0.4: Mackensen had recently led the German and Austro-Hungarian armies in the highly successful and victorious Gorlice-Tarnów Offensive of the Central Powers against the Russian army on the Eastern Front.
  Fact 0.5: Mackensen's army group was created specifically to wage war against the Serbian army in the pre-1913 borders of the country ('Old Serbia').
  Fact 0.6: Mackensen's army group was created to defeat the Serbian army wherever it found it.
  Fact 0.7: Mackensen's army group was created to open the land route between Hungary and Bulgaria.
  Fact 0.8: As commander, Mackensen acted independently.
  Fact 0.9: Mackensen received his directives only from the German High Command.
  Fact 0.10: The field marshal's orders to his Bulgarian forces had to be relayed to the commander of the 1st Army by the Bulgarian General Staff.
  Fact 0.11: The relay of orders through the Bulgarian General Staff left room for the Bulgarian General Staff to intervene when needed.
  Fact 0.12: According to the convention, the Bulgarian commander-in-chief retained full and direct control over the Bulgarian 2nd Army.
  Fact 0.13: According to the convention, the Bulgarian commander-in-chief retained full and direct control over the 2nd Army's operations in Vardar Macedonia.

Retrieved items:
<item 1>
Bulgaria during World War I
Allied representatives met with the leaders of the Bulgarian opposition parties and also provided generous financial support for opposition newspapers ; they
even attempted to bribe high - ranking government officials . Germany and Austria - Hungary were not willing to remain on the sidelines and dispatched to
Bulgaria Duke John Albert of Mecklenburg , the former ambassador to the Ottoman Empire Hans Freiherr von Wangenheim and Prince Hohenlohe , who openly declared
that after the defeat of Serbia , Bulgaria would assume hegemony of the Balkans . What seized Bulgarian interest the most was indeed the balance of military
power . The situation on the major European fronts was at that time developing markedly in favor of the Central Powers , and while the Allied operation in
Gallipoli turned into a costly stalemate , the Russians were being driven out of Galicia and Poland . Under these circumstances . the Central Powers were hoping
to secure Bulgaria at last . Still , it took Entente diplomacy more than a month to give an answer to Radoslavov 's questions and the reply proved far from
satisfactory . In reality , it hardly differed from the offer the Allies presented in May .
</item 1>

<item 2>
Bulgaria during World War I
The build - up of Serbian forces along the Bulgarian border peaked by the first week of October 1915 , when 145 battalions , 25 squadrons and 316 guns were
concentrated and prepared for operations against Bulgaria . These forces represented half the entire Serbian Army of 288 battalions , 40 squadrons and 678 guns
. The plan relied heavily on the support of the Allies , from whom the Serbians expected to draw another 150,000 men for the defense of Vardar Macedonia . The
Serbian government pressed this issue before the governments of the major Entente powers , but was not able to negotiate any commitment on their part . France ,
Britain and Russia were unable and unwilling to dispatch large numbers of troops , and instead felt that Greece , which had a defensive treaty with Serbia ,
should act in case of a Bulgarian attack . Allied inactivity allowed the Central Powers to continue their preparations for the offensive undisturbed . By early
October , however , the Austro - Hungarians were unable to furnish the required minimum of 6 divisions for the attack , so the Germans had to step in with
additional forces .
</item 2>

<item 3>
Bulgaria during World War I
The summer months of 1915 saw a decisive clash between the diplomacy of the Entente and the Central Powers . Marcel Dunan , a young French historian , reporter
for the French press and witness of the critical events , summarized the importance of this period for the entire course of the war by simply naming it the ``
Bulgarian Summer '' of 1915 . Bulgaria 's strategic geographic position and strong army now more than ever could provide a decisive advantage to the side that
managed to win its support . For the Allies , Bulgaria could provide needed support to Serbia , shore up Russia 's defenses , and effectively neutralize the
Ottoman Empire , while it could ensure the defeat of Serbia for the Central Powers , cut off Russia from its allies and open the way to Constantinople , thus
securing the continuous Ottoman war effort . Both sides had promised more or less the fulfillment of Bulgaria 's national aspirations , and the only problem
facing the Bulgarian prime minister was how to secure maximum gains in exchange for minimum commitments . During this time , many Entente and Central Powers
dignitaries were sent to Sofia in an effort to secure Bulgaria 's friendship and support .
</item 3>

<item 4>
Bulgaria during World War I
The forces , under the overall command of Field Marshal Mackensen , were deployed in the German 11th Army , with 7 German divisions led by General Max von
Gallwitz , and the Austro - Hungarian 3rd Army , with 4 Austro - Hungarian and 3 German divisions led by General Hermann Kövess von Kövessháza . On 6 October
1915 , Mackensen opened the offensive , as scheduled , with a powerful artillery barrage along the Sava -- Danube front and on the next day , the main body of
his forces crossed the rivers . According to the convention , Bulgaria was obliged to move against Serbia within five days of the German and Austo - Hungarian
attack , but owing to a delay in the concentration of some of the forces needed , the schedule could not be kept . The Serbians were surprised by Bulgarian
inactivity and were forced to begin shifting part of their forces from the Bulgarian border to face the Germans and Austro - Hungarians to the north , which
eventually allowed their eastern neighbors to finish their preparations undisturbed . The Bulgarians deployed two field armies with a combined strength of
almost 300,000 men .
</item 4>

<item 5>
Bulgaria during World War I
In reality , it hardly differed from the offer the Allies presented in May . Once again the promises lacked a clear guarantee that Serbia would cede the desired
lands and there was not even a mention of Southern Dobrudja . In the eyes of the Bulgarians , this was a manifestation of Entente helplessness in the face of
the conflicting ambitions of its smaller Balkan allies . The diplomatic positions of the Central Powers in Sofia were strengthened immensely , forcing the
Bulgarian tsar and prime minister to assume a course towards a final alignment of the country to the side of the Central Powers . In August , a Bulgarian
military mission led by Colonel Petar Ganchev , a former military attaché in Berlin , was dispatched to Germany to work out the details for a military
convention . Almost at the same time , the Minister of War Lieutenant General Ivan Fichev resigned and was replaced as minister by the pro-German Major General
Nikola Zhekov . Radoslavov also entered into talks with the Ottoman Empire , trying to gain concessions in exchange for Bulgarian benevolent neutrality .
</item 5>

<item 6>
Bulgaria during World War I
In November , while the decisive Serbian defeat unfolded , the French attempted to exert pressure on the Bulgarian 2nd Army , but were soon forced to halt their
attempts to drive north . The forces of General Maurice Sarrail that consisted of three French and one British division dug in along an 80 - kilometer front
from the river Cherna to Lake Doiran . With the fall of Pristina , Generail Sarrail realized that the Allies could no longer help the Serbians and decided to
begin pulling back his forces to Salonika . The Bulgarian High Command shifted its focus to the Allies in Macedonia and decided that the time was right to go on
the offensive . Several days were lost , however , in scouting , and it was only on 3 December that the 2nd army commenced a general advance . Nonetheless , the
French were able to retreat in good order towards Salonika . They were soon followed by the British , who were defeated at the Battle of Kosturino . On 11
December , the Bulgarian divisions reached the Greek border , where they were ordered to halt and warned repeatedly not to cross .
</item 6>

<item 7>
Bulgaria during World War I
The Germans and Austrians then undertook new counterattacks to restore their positions . Finally , in May 1915 , Italy entered the war on the side of the
Entente . Under these circumstances , the military and political value of the neutral Balkan countries increased significantly . The military successes of each
warring side were often a major asset in their diplomatic courtship of Bulgaria . Thus when Przemyśl fell and the Anglo - French landed in the Dardanelles ,
Radoslavov expressed greater interest in negotiations with the Entente . The leading role of Britain in the Gallipoli Campaign of 1915 made it a natural driving
force behind the revival of Entente attempts to acquire Bulgaria as an ally . The British realized that the key to winning Bulgaria was in Vardar Macedonia ,
and they suggested to Sazonov that Serbia should be prepared to cede the uncontested zone in exchange for Austrian territory . The Russian foreign minister
decided to stand behind this proposition , even though he found it rather vague , as long as it could turn Bulgaria against the Ottoman Empire .
</item 7>

<item 8>
Bulgaria during World War I
The failure of Russian diplomacy , and the Entente Cordiale among Russia , France , and Great Britain that stood behind it , was a victory for Austria - Hungary
, which sought to undermine the unity between the Balkan countries . In June , the new Bulgarian government was asked by the Bulgarian General Staff to either
take aggressive action or order demobilization within 10 days . The senior Bulgarian commanders were concerned by the new alliance between Serbia and Greece and
the growing restlessness in the army , which had been in the field since September 1912 . Danev was preparing to leave for Russia where a new attempt to solve
the problem was made by Tsar Ferdinand and General Mihail Savov , who decided to make a demonstration to Serbia , Greece and the Entente by ordering two of the
Bulgarian armies to attack and consolidate their positions in Macedonia on 16 June . Mote than a day later , Danev ordered Savov to stop the fighting and the
latter obeyed , despite orders for the continuation of the attack given to him by the tsar . The Serbians and Greeks , however , were not willing to let this
opportunity pass and declared war on Bulgaria .
</item 8>

<item 9>
Bulgaria during World War I
As a result of this delay , the Serbians concentrated greater forces against the Bulgarian 2nd Army , which was the main obstacle sitting between them and the
Allies , but also the greatest threat to their retreat routes leading to Albania . Thus , when the operation started , the Serbians were not only able to resist
the 2nd Army , but also launch a desperate attempt to break through it at Kacanik and reach the Allies . They succeeded in doing so because of the slow advance
of the Austro - German and Bulgarian forces from the north and east due to the bad weather , bad roads and overextended supply lines . Mackensen had even pulled
back most of the 11th Army , leaving only two divisions in the first line , which greatly reduced the already weak will of the German forces to advance rapidly
. Despite this , the exhausted Serbians were not able to break through the northern group of the 2nd Army and retreated .
</item 9>

<item 10>
Bulgaria during World War I
The end of neutrality ( edit ) As 1914 came to an end , Bulgaria remained on the sidelines of World War I. Popular opinion lacked enthusiasm for entering the
conflict and supported the country 's stance of neutrality . At this point , Prime Minister Radoslavov adopted a `` wait and see '' policy while at the same
time he successfully probed the abilities of the warring alliances to satisfy Bulgarian territorial ambitions . A final commitment could be made only when one
of the sides had gained a decisive military advantage and had firmly guaranteed the fulfillment of Bulgarian national ideals . On the battlefields far from
Bulgaria , the war had entered a long period of stalemate with no side appearing to gain the upper hand . On the Western Front in February 1915 , the French
failed to break the German lines at the First Battle of Champagne , while further attempts at the Second Battle of Artois during May also came to an
unsuccessful conclusion . The Germans had decided to focus their efforts on the Eastern Front , where they had considerable success against the Russians in the
Second Battle of the Masurian Lakes in February 1915 , but their gains were largely negated at the Siege of Przemyśl in March .
</item 10>

<item 11>
Bulgaria during World War I
Strategic geographic location and a strong military establishment made the country a desired ally for both warring coalitions , but Bulgaria 's regional
aspirations were difficult to satisfy because they included territorial claims against four Balkan countries . As the war progressed , the Central Powers of
Austria - Hungary and the German Empire found themselves in a better position to fulfil Bulgarian demands and persuaded the country to join their cause in
September 1915 . Though the smallest member of the Central Powers in area and in population , Bulgaria made vital contributions to their common war effort . Its
entry to the war heralded the defeat of Serbia , thwarted the foreign - policy goals of Romania , and ensured the continuation of the Ottoman war effort by
providing a geographical conduit for material assistance from Germany to Istanbul . Though the Balkan theatre of the war saw successful campaigns of rapid
movement in 1915 and 1916 , the conflict degraded into a state of attritional trench warfare on both the Northern and the Southern Bulgarian Fronts after most
Bulgarian territorial aspirations had been satisfied . This period of the war substantially weakened the Bulgarian economy , created various supply problems and
reduced the health and morale of Bulgarian troops on the front lines .
</item 11>

<item 12>
Bulgaria during World War I
In addition , Germany and Austria - Hungary guaranteed the Bulgarian government a war loan of 200,000,000 francs and in case the war lasted longer than four
months , they guaranteed an additional supplementary loan . The third documented was concluded at the German Eastern military headquarters in Pless by the Chief
of the German General Staff Erich von Falkenhayn , the Chief of the Austro - Hungarian General Staff Count Franz Conrad von Hötzendorf and the delegate of the
Bulgarian government , Colonel Peter Ganchev . It was a military convention detailing the plan for the final defeat and conquest of Serbia . Germany and Austria
- Hungary were obliged to act against Serbia within thirty days of the signing of the convention , while Bulgaria had to do the same within 35 days of that date
. Germany and Austria - Hungary were to field at least six infantry divisions for the attack , and Bulgaria at least four infantry divisions according to their
established tables and organization . All these forces were to be placed under the command of Generalfeldmarschall August von Mackensen , whose task was `` to
fight the Serbian Army wherever he finds it and to open and insure as soon as possible a land connection between Hungary and Bulgaria '' .
</item 12>

<item 13>
Bulgaria during World War I
Austria - Hungary and Bulgaria Bulgarian -- Ottoman convention Mobilization Commanders Bulgaria Nikola Zhekov Kliment Boyadzhiev Dimitar Geshov Georgi Todorov
Ivan Lukov Stefan Nerezov Vladimir Vazov Entente : Serbia : Radomir Putnik Živojin Mišić Stepa Stepanović Petar Bojović Pavle Jurišić Šturm ; France : Maurice
Sarrail Adolphe Guillaumat Louis Franchet d'Espèrey ; United Kingdom : Bryan Mahon George Milne ;
</item 13>

<item 14>
League of Nations
Race to the Sea First Battle of Ypres 1915 Second Battle of the Masurian Lakes Second Battle of Ypres Battle of Gallipoli Second Battle of Artois Battles of the
Isonzo Gorlice -- Tarnów Offensive Great Retreat Second Battle of Champagne Kosovo Offensive Siege of Kut Battle of Loos 1916 Erzurum Offensive Battle of Verdun
Lake Naroch Offensive Battle of Asiago Battle of Jutland Battle of the Somme first day Brusilov Offensive Baranovichi Offensive Battle of Romani Monastir
Offensive Battle of Transylvania 1917 Capture of Baghdad First Battle of Gaza Zimmermann Telegram Second Battle of Arras Second Battle of the Aisne Kerensky
Offensive Third Battle of Ypres ( Passchendaele ) Battle of Mărășești Battle of Caporetto Southern Palestine Offensive Battle of Cambrai Armistice of Erzincan
1918 Operation Faustschlag Treaty of Brest - Litovsk Spring Offensive Second Battle of the Marne Battle of Baku Hundred Days Offensive Vardar Offensive Battle
of Megiddo Third Transjordan attack Meuse - Argonne Offensive Battle of Vittorio Veneto Battle of Aleppo
</item 14>

<item 15>
Bulgaria during World War I
The mood in Saint Petersburg was far less optimistic , as the Russians were aware that the price tag of Romania 's entry into the war would include Bessarabia
and also feared that its intervention would only extend the already huge Eastern Front . The initial reaction of the Central Powers to the declaration of
neutrality was similar to that of the Entente . Germany and Austria - Hungary in particular were weighing the possibility of encouraging immediate Bulgarian
intervention against Serbia , because the neutrality of Italy and Romania , countries that had been their allies prior to the outbreak of the war , was a major
defeat for German and Austrian diplomacy . Radoslavov , who was generally pro-German , engaged in talks with the German and Austro - Hungarian ambassadors as
early as July 1914 , but in the end he preferred to reaffirm Bulgaria 's neutrality . On other diplomatic fronts , the prime minister achieved greater results
with the signing of a secret treaty between Bulgaria and the Ottoman Empire on 6 August 1914 . This was a mutual defense pact that would come into effect if
either party was attacked by another Balkan power . Both countries pledged not to attack other Balkan countries without consultation with each other .
</item 15>

<item 16>
League of Nations
Pacific and South Atlantic Oceans Papeete Madras Penang Cocos Coronel Falkland Islands Más a Tierra Principal participants ( people ) Entente powers Belgium
Brazil China France French Empire Greece Italy Japan Montenegro Portuguese Empire Romania Russia Russian Empire Russian Republic Serbia United Kingdom British
Empire United States Central Powers Germany Austria - Hungary Ottoman Empire Bulgaria Timeline Pre-War conflicts Scramble for Africa ( 1880 -- 1914 ) Russo -
Japanese War ( 1905 ) First Moroccan ( Tangier ) Crisis ( 1905 -- 06 ) Agadir Crisis ( 1911 ) Italo - Turkish War ( 1911 -- 12 ) French conquest of Morocco (
1911 -- 12 ) First Balkan War ( 1912 -- 13 ) Second Balkan War ( 1913 ) Prelude Origins Sarajevo assassination Anti-Serb riots in Sarajevo July Crisis Autumn
1914 Battle of the Frontiers Battle of Cer First Battle of the Marne Siege of Tsingtao Battle of Tannenberg Battle of Galicia Battle of the Masurian Lakes
Battle of Kolubara Battle of Sarikamish Race to the Sea First Battle of Ypres 1915 Second Battle of the Masurian Lakes
</item 16>

<item 17>
Bulgaria during World War I
Russia : Andrei Zayonchkovski Vladimir Sakharov Field Armies Third Army Battles 1916 Battle of Turtucaia Battle of Dobrich First Cobadin Flămânda Offensive
Second Cobadin Battle of Bucharest Outcome 1918 Treaty of Brest - Litovsk Armistice of Focșani Treaty of Bucharest Protocol of Berlin Outcome Armistice of
Salonica Vladaya revolt Treaty of Neuilly - sur - Seine Others Bulgarian administration in Kosovo Anti-military propaganda Ferdinand Vasil Radoslavov Aleksandar
Malinov Aleksandar Stamboliyski Aleksandar Protogerov August von Mackensen Boris Drangov Vladimir Vazov Georgi Todorov ( general ) Ivan Kolev Kliment Boyadzhiev
Dimitar Geshov Ivan Lukov Konstantin Zhostov Krastyu Zlatarev Nikola Zhekov Panteley Kiselov Stefan Toshev Stefan Nerezov Todor Kantardzhiev Retrieved from ``
https://en.wikipedia.org/w/index.
</item 17>

<item 18>
Graph query row:
entity: Central Powers
relationship: RELATED_TO
related: Russia
detail: None
</item 18>

<item 19>
Bulgaria during World War I
By the middle of December , the entire Kingdom of Serbia was occupied by the armies of the Central Powers and the Allies were pushed back to Salonika by the
Bulgarians . Within two months of its entry into the war Bulgaria , achieved its main war goal : the conquest of Vardar Macedonia . For the duration of military
operations against Serbia and the Entente in 1915 , the Bulgarian Army committed a total of around 424,375 men , while its casualties were held to around 37,000
men . By the end of 1915 , the Central Powers had established firm and unbroken control over a vast territory that stretched from the North Sea to Mesopotamia .
They also drew great political and military dividends from the defeat and occupation of Serbia . Bulgaria conquered almost all the territory it desired ,
Germany gained unrestricted access to the natural resources of Ottoman Asia , the Ottomans received much needed German matériel assistance and Austria - Hungary
secured its southern flank and could completely focus its attention on the Russian and Italian fronts .
</item 19>

<item 20>
League of Nations
Civil War ( 1922 -- 23 ) Aspects Opposition Pacifism Anti-war movement Deployment Schlieffen Plan ( German ) Plan XVII ( French ) Warfare Military engagements
Naval warfare Convoy system Air warfare Cryptography Room 40 Horse use Poison gas Railways Strategic bombing Technology Trench warfare Total war Christmas truce
Last surviving veterans Civilian impact Atrocities Prisoners Casualties Economic history 1918 flu pandemic Destruction of Kalisz Rape of Belgium German
occupation of Belgium German occupation of Luxembourg German occupation of northeastern France Ober Ost Ottoman people Armenian Genocide Assyrian genocide
Pontic Greek genocide Urkun ( Kyrgyzstan ) Blockade of Germany Women Australia Popular culture German prisoners of war in the United States Agreements Partition
of the Ottoman Empire Sykes -- Picot Agreement Agreement of Saint - Jean - de-Maurienne French - Armenian Agreement Damascus Protocol Paris Peace Conference
Venizelos -- Tittoni agreement Treaties Treaty of Brest - Litovsk Treaty of Lausanne Treaty of London Treaty of Neuilly Treaty of St.
</item 20>
=== END ITEM id=87787fc85752f682 ===

=== ITEM id=745be0c34eb20e36 ===
Gold sentences and facts:
Sentence 0: Due to the high salinity , very few fish species can tolerate living in the Salton Sea . Introduced tilapia are the main fish that can tolerate the high salinity levels and pollution . Other freshwater fish species live in the rivers and canals that feed the Salton Sea , including threadfin shad , carp , red shiner , channel catfish , white catfish , largemouth bass , mosquitofish , sailfin molly , and the vulnerable desert pupfish .
  Fact 0.0: Due to the high salinity, very few fish species can tolerate living in the Salton Sea.
  Fact 0.1: Introduced tilapia are the main fish that can tolerate the high salinity levels and pollution.
  Fact 0.2: Other freshwater fish species live in the rivers and canals that feed the Salton Sea.
  Fact 0.3: Threadfin shad live in the rivers and canals that feed the Salton Sea.
  Fact 0.4: Carp live in the rivers and canals that feed the Salton Sea.
  Fact 0.5: Red shiner live in the rivers and canals that feed the Salton Sea.
  Fact 0.6: Channel catfish live in the rivers and canals that feed the Salton Sea.
  Fact 0.7: White catfish live in the rivers and canals that feed the Salton Sea.
  Fact 0.8: Largemouth bass live in the rivers and canals that feed the Salton Sea.
  Fact 0.9: Mosquitofish live in the rivers and canals that feed the Salton Sea.
  Fact 0.10: Sailfin molly live in the rivers and canals that feed the Salton Sea.
  Fact 0.11: Desert pupfish live in the rivers and canals that feed the Salton Sea.
  Fact 0.12: Desert pupfish are vulnerable.

Retrieved items:
<item 1>
The Salton Sea’s salinity is about 56 g/L—higher than the Pacific Ocean’s 35 g/L but within the Great Salt Lake’s 50–270 g/L range. Salinity has been rising
roughly 3% annually, while about 4 million short tons of salt enter the valley each year. The excerpt lists sections on the sea’s history, ecology, fish and
bird populations, increasing salinity, and remediation proposals.
</item 1>

<item 2>
Salton Sea
Originally , it was feared that the waterfall would recede upstream to the true main path of the Colorado , becoming up to 100 to 300 feet ( 30 to 91 m ) high ,
at which point it would be practically impossible to fix the problem . Salton Sea As the basin filled , the town of Salton , a Southern Pacific Railroad siding
, and Torres - Martinez Native American land were submerged . The sudden influx of water and the lack of any drainage from the basin resulted in the formation
of the Salton Sea . The U.S. Navy conducted a preliminary inspection of the Salton Sea in January 1940 , and the Salton Sea Test Base ( SSTB , run by Sandia
Labs ) was initially commissioned as the Naval Auxiliary Air Station , Salton Sea , in October 1942 . The SSTB , just to the south - east of Salton City ,
originally functioned as an operational and training base for seaplanes .
</item 2>

<item 3>
The Salton Sea is a shallow, saline, endorheic rift lake on the San Andreas Fault in California’s Imperial and Coachella valleys. In the Colorado Desert, it
lies 236 feet below sea level (January 2018), reaches 43 feet deep, and holds about 6 million acre-feet of water. It is fed by the New, Whitewater, and Alamo
rivers, agricultural runoff, drainage systems, and creeks. Nearby settlements include Bombay Beach, Desert Beach
</item 3>

<item 4>
The Salton Sea is an endorheic rift lake in California’s Colorado Desert, spanning Imperial and Riverside counties near 33.3°N, 115.8°W. Its inflows include the
Alamo, New, and Whitewater rivers; it has no outflow. The basin covers about 8,360 square miles across the United States and Mexico, and the lake’s surface area
is about 343 square miles. Its salinity is roughly 44,000 mg/L
</item 4>

<item 5>
Salton Sea
San Diego County Water Authority . Retrieved 2014 - 10 - 14 . Jump up ^ See http://www.usbr.gov/lc/region/programs/SaltonSea_2004-2014.xlsx , linked at
https://www2.usgs.gov/saltonsea/monitoring.html Jump up ^ Khaled M. Bali ( 5 October 2013 ) . `` Salton Sea and Salinity '' . UC Davis , Cooperative Extension
Imperial County . Retrieved 2015 - 06 - 29 . The salinity of the Pacific Ocean is approximately 35,000 mg / l ( 1 ppm = 1 mg / l ) . Colorado River water
salinity is about 650 -- 700 mg / L. Salton Sea salinity is about 44,000 mg / L , that is approximately 4.4 % salt . The amount of salts that is deposited in
the Imperial Valley agricultural land with irrigation water is approximately four million tons of salts annually . Jump up ^ Alles , DL ( 2007 - 08 - 06 ) . ``
Geology of the Salton Trough '' ( PDF ) .
</item 5>

<item 6>
Salton Sea
1 Past efforts and proposals for a sea level canal 3.1. 2 State restoration plan 4 Earthquake geology 5 Water temperature 6 In popular culture 7 See also 8
References 9 Further reading 10 External links History ( edit ) The area was once part of a vast inland sea that covered a large area of Southern California .
Geologists estimate that for three million years , at least through all the years of the Pleistocene glacial age , a large delta was deposited by the Colorado
River in the southern region of the Imperial Valley . Eventually , the delta reached the western shore of the Gulf of California , creating a barrier that
separated the area of the Salton Sea from the northern reaches of the Gulf . Were it not for this barrier the entire Salton Sink along with the Imperial Valley
would be submerged as the Gulf would extend as far north as Indio . Since the exclusion of the ocean , the Salton Basin has over the ages been alternately a
freshwater lake , an increasingly saline endorheic lake , and a dry desert basin , depending on river flows and the balance between inflow and evaporative loss
.
</item 6>

<item 7>
Salton Sea
Surface water temperature ( Sandy Beach ) Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec 57 ° F 14 ° C 57 ° F 14 ° C 64 ° F 18 ° C 72 ° F 22 ° C 77 ° F 25 ° C
82 ° F 28 ° C 90 ° F 32 ° C 91 ° F 33 ° C 86 ° F 30 ° C 81 ° F 27 ° C 72 ° F 22 ° C 61 ° F 17 ° C In popular culture ( edit ) An abandoned boat stuck in the
ground , close to the west coast marina of the Salton Sea Films The documentary Plagues & Pleasures on the Salton Sea ( which premiered at the 2004 Slamdance
Film Festival and , with the addition of John Waters as narrator , premiered at the Provincetown International Film Festival in Massachusetts and opened in
select theaters on February 24 , 2006 ) , covers the first 100 years of the Salton Sea , along with the environmental issues and offbeat residents of the region
.
</item 7>

<item 8>
The Salton Sea formed when the Colorado River overflowed an engineered canal and flooded the basin for two years. About 15 by 35 miles, it covers roughly
343–350 square miles, making it California’s largest lake. Agricultural runoff and rainfall sustain it, but a 2003 water agreement was expected to lower water
levels significantly from 2013–2021. In 2018, California received 11 proposals to increase inflow and reduce toxic dust, but selected none. The
</item 8>

<item 9>
Salton Sea
A lake exists only during times it is replenished by the rivers and rainfall , a cycle that has repeated itself many times over hundreds of thousands of years ,
perhaps cycling every 400 to 500 years . Evidence that the basin was occupied periodically by multiple lakes includes wave - cut shorelines at various
elevations preserved on the hillsides of the east and west margins of the present lake , the Salton Sea . These indicate that the basin was occupied
intermittently as recently as a few hundred years ago . The last of the Pleistocene lakes to occupy the basin was Lake Cahuilla , also periodically identified
on older maps as Lake LeConte or the Blake Sea , after American professor and geologist William Phipps Blake . Throughout the Spanish period of California 's
history , the area was referred to as the `` Colorado Desert '' after the Colorado River . In a railroad survey completed in 1855 , it was called `` the Valley
of the Ancient Lake '' . On several old maps from the Library of Congress , it has been found labeled `` Cahuilla Valley '' ( after the local Native American
tribe ) and `` Cabazon Valley '' ( after a local Native American chief -- Chief Cabazon ) .
</item 9>

<item 10>
The Salton Sea is a shallow, saline, landlocked lake in California’s Imperial and Coachella valleys, accidentally created when the Colorado River breached
irrigation works in 1905. Its history includes earlier Lake Cahuilla cycles, military use, and resort communities. Reduced inflows from drought and water
transfers have raised salinity and worsened algal blooms, fish kills, exposed-bed dust, and wildlife habitat loss, despite its importance to hundreds of bird
species and the Pacific Flyway. Research also
</item 10>

<item 11>
Colorado River flooding submerged Salton, railroad facilities, and Torres-Martinez lands, forming the undrained Salton Sea. A Navy test base operated there from
1942 to 1978. Mid-century resorts later declined as agricultural runoff increased salinity and pollution. Eutrophication, fish kills, exposed lakebed, dust, and
disrupted bird migration worsened with reduced inflow, especially after water transfers. Restoration proposals since 1955 include impoundments, wetlands, and
importing
</item 11>

<item 12>
Salton Sea
depth 43 ft ( 13 m ) Water volume 6,000,000 acre ⋅ ft ( 7.4 km ) Surface elevation − 236 ft ( − 71.9 m ) ( below sea level ) Settlements Bombay Beach , Desert
Beach , Desert Shores , Salton City , Salton Sea Beach , North Shore References U.S. Geological Survey Geographic Names Information System : Salton Sea Map of
the Salton Sea drainage area The Salton Sea is a shallow , saline , endorheic rift lake located directly on the San Andreas Fault , predominantly in California
's Imperial and Coachella valleys . The lake occupies the lowest elevations of the Salton Sink in the Colorado Desert of Imperial and Riverside Counties in
Southern California . Its surface is 236.0 ft ( 71.9 m ) below sea level as of January 2018 . The deepest point of the sea is 5 ft ( 1.5 m ) higher than the
lowest point of Death Valley . The sea is fed by the New , Whitewater , and Alamo rivers , as well as agricultural runoff , drainage systems , and creeks .
</item 12>

<item 13>
Salton Sea
Ecology ( edit ) See also : Sonny Bono Salton Sea National Wildlife Refuge § Wildlife Fish population ( edit ) Due to the high salinity , very few fish species
can tolerate living in the Salton Sea . Introduced tilapia are the main fish that can tolerate the high salinity levels and pollution . Other freshwater fish
species live in the rivers and canals that feed the Salton Sea , including threadfin shad , carp , red shiner , channel catfish , white catfish , largemouth
bass , mosquitofish , sailfin molly , and the vulnerable desert pupfish . Avian population ( edit ) The Salton Sea has been termed a `` crown jewel of avian
biodiversity '' by Dr. Milt Friend of the Salton Sea Science Office . Over 400 species have been documented at the Salton Sea . The most diverse and probably
the most significant populations of bird life in the continental United States are hosted , rivaled only by Big Bend National Park in Texas . It supports 30 %
of the remaining population of the American white pelican . The Salton Sea is also a major resting stop on the Pacific Flyway .
</item 13>

<item 14>
The Salton Sea’s lack of an outlet and changing agricultural inflows have driven salinity above 5%, while pollution and algal blooms have caused mass fish
die-offs. Introduced tilapia and salt-tolerant desert pupfish are among the few fish able to survive. Despite its ecological stress, the sea supports more than
400 bird species, hosts about 30% of the remaining American white pelican population, and is a major Pacific Flyway stop. Fish carcasses and the pervasive,
</item 14>

<item 15>
Salton Sea
The resulting outflow overwhelmed the engineered canal , and the river flowed into the Salton Basin for two years , filling the historic dry lake bed and
creating the modern sea , before repairs were completed . While it varies in dimensions and area with fluctuations in agricultural runoff and rainfall , the
Salton Sea is about 15 miles ( 24 km ) by 35 miles ( 56 km ) . With an estimated surface area of 343 square miles ( 890 km ) or 350 square miles ( 910 km ) ,
the Salton Sea is the largest lake in California . The average annual inflow is less than 1,200,000 acre feet ( 1.5 km ) , which is enough to maintain a maximum
depth of 43 feet ( 13 m ) and a total volume of about 6,000,000 acre feet ( 7.4 km ) . However , due to changes in water apportionments agreed upon for the
Colorado River under the Quantification Settlement Agreement of 2003 , the overall water level of the sea is expected to decrease significantly between 2013 and
2021 .
</item 15>

<item 16>
Salton Sea
Salton Sea - wikipedia Salton Sea Jump to : navigation , search For other uses , see Salton Sea ( disambiguation ) . Salton Sea Location Colorado Desert
Imperial and Riverside Counties , California , U.S. Coordinates 33 ° 18 ′ N 115 ° 48 ′ W ﻿ / ﻿ 33.3 ° N 115.8 ° W ﻿ / 33.3 ; - 115.8 Coordinates : 33 ° 18 ′ N
115 ° 48 ′ W ﻿ / ﻿ 33.3 ° N 115.8 ° W ﻿ / 33.3 ; - 115.8 Type Endorheic rift lake Primary inflows Alamo River New River Whitewater River Primary outflows None
Catchment area 8,360 square miles ( 21,700 km ) Basin countries United States , Mexico Surface area 343 sq mi ( 889 km ) Max .
</item 16>

<item 17>
Salton Sea
The Salton Sea is also a major resting stop on the Pacific Flyway . On 18 November 2006 , a Ross 's gull , a high Arctic bird , was sighted and photographed
there . Increasing salinity ( edit ) Dead fish on the western shore of Salton City The lack of an outflow means the Salton Sea does not have a natural
stabilization system ; it is very dynamic . Fluctuations in the water level caused by variations in agricultural runoff , the ancient salt deposits in the lake
bed , and the relatively high salinity of the inflow feeding the sea are all causing ever - increasing salinity . The body was initially a freshwater lake , but
by the 1960s its rising salinity had begun to jeopardize some of the species in it . With a salinity now exceeding 5.0 % w / v ( saltier than seawater ) , most
species of fish can no longer survive there . A freshwater fish notable for its ability to withstand the rising salinity of the Salton Sea , the desert pupfish
, can survive salinities ranging from 0.0 % to 7.0 % .
</item 17>

<item 18>
At the Salton Sea, winter lows can reach 50°F (10°C), while summer highs reach 95°F (35°C). Sandy Beach surface water temperatures range from 57°F (14°C) in
January and February to 91°F (33°C) in August, then cool to 61°F (17°C) in December. The documentary *Plagues & Pleasures on the Salton Sea* explores the sea’s
first century, environmental problems, and unconventional residents; it premiered
</item 18>

<item 19>
Salton Sea
Fertilizer runoffs have resulted in eutrophication , with large algal blooms and elevated bacterial levels . By 2014 , large swaths of lake bed were exposed and
salt levels drastically increased due to mandated water transfers to metropolitan areas along the coast and other factors , limiting the water inflow . Besides
the resulting fish kills , the shrinking lake interrupts the bird migration , causes dust clouds , and impacts local tourism negatively . Remediation efforts (
edit ) Past efforts and proposals for a Sea level canal ( edit ) Map of New River and Alamo River courses Alternatives for `` saving '' the Salton Sea have been
evaluated since 1955 . The New River passes from Mexicali , Baja California , to the Imperial Valley , and on to the Salton Sea . Much of the current interest
in the sea was sparked in the 1990s by Congressman Sonny Bono . His widow , Mary Bono Mack , elected to fill his seat , has continued to be interested in the
Salton Sea , as has Representative Jerry Lewis of Redlands . In 1998 , the Sonny Bono Salton Sea Restoration Project was named for the politician .
</item 19>

<item 20>
Salton Sea
Many of the species of fish that lived in the sea have been killed off by the combination of pollutants , salt levels , and algal blooms . Dead fish have been
known to wash up in mass quantities on the beaches . The smell of the lake , combined with the stench of the decaying fish , also contributed to the decline of
the tourist industry around the Salton Sea . Many people now visit the Salton Sea and the surrounding settlements to explore the abandoned structures . The town
of Niland is 1.5 miles ( 3 km ) southeast of the sea , with a population of 1,006 . Evidence of geothermal activity is also visible . Mudpots and mud volcanoes
are found on the eastern side of the Salton Sea . A number of geothermal electricity generation plants are located along the southeastern shore of the Salton
Sea in Imperial County . The US Geological Survey describes the smell as `` objectionable '' , `` noxious '' , `` unique '' , and `` pervasive '' .
</item 20>
=== END ITEM id=745be0c34eb20e36 ===
