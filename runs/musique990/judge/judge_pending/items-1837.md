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

=== ITEM id=56a0e06aa651a0b8 ===
Gold sentences and facts:
Sentence 0: During Jason's absence, Pelias intended to kill Aeson. However, Aeson committed suicide by drinking bull's blood. His wife killed herself as well, and Pelias murdered their infant son Promachus.
  Fact 0.0: During Jason's absence, Pelias intended to kill Aeson.
  Fact 0.1: Aeson committed suicide by drinking bull's blood.
  Fact 0.2: Aeson's wife killed herself as well.
  Fact 0.3: Pelias murdered the infant son Promachus of Aeson and his wife.
Sentence 1: In Greek mythology, the Golden Fleece (Greek: χρυσόμαλλον δέρας chrysómallon déras) is the fleece of the gold - haired winged ram, which was held in Colchis. The fleece is a symbol of authority and kingship. It figures in the tale of the hero Jason and his crew of Argonauts, who set out on a quest for the fleece by order of King Pelias, in order to place Jason rightfully on the throne of Iolcus in Thessaly. Through the help of Medea, they acquire the Golden Fleece. The story is of great antiquity and was current in the time of Homer (eighth century BC). It survives in various forms, among which the details vary.
  Fact 1.0: In Greek mythology, the Golden Fleece is the fleece of the gold-haired winged ram, which was held in Colchis.
  Fact 1.1: The Golden Fleece is written in Greek as χρυσόμαλλον δέρας (chrysómallon déras).
  Fact 1.2: The Golden Fleece is a symbol of authority and kingship.
  Fact 1.3: The Golden Fleece figures in the tale of the hero Jason and his crew of Argonauts.
  Fact 1.4: Jason and his Argonauts set out on a quest for the Golden Fleece by order of King Pelias.
  Fact 1.5: Jason's quest for the Golden Fleece was to place Jason rightfully on the throne of Iolcus in Thessaly.
  Fact 1.6: Through the help of Medea, Jason and his crew acquire the Golden Fleece.
  Fact 1.7: The story of the Golden Fleece is of great antiquity.
  Fact 1.8: The story of the Golden Fleece was current in the time of Homer (eighth century BC).
  Fact 1.9: The story of the Golden Fleece survives in various forms.
  Fact 1.10: The details of the story vary among its forms.

Retrieved items:
<item 1>
Peter Agricola
Peter Agricola (June 29, 1525 – July 5 or 7, 1585) was a German Renaissance humanist, educator, classical scholar and theologian, diplomat and statesman,
disciple of Martin Luther, friend and collaborator of Philipp Melanchthon.
</item 1>

<item 2>
Cap of invisibility
In classical mythology, the Cap of Invisibility (Ἅϊδος κυνέην (H) aïdos kuneēn in Greek, lit. dog - skin of Hades) is a helmet or cap that can turn the wearer
invisible. It is also known as the Cap of Hades, Helm of Hades, or Helm of Darkness. Wearers of the cap in Greek myths include Athena, the goddess of wisdom,
the messenger god Hermes, and the hero Perseus. The Cap of Invisibility enables the user to become invisible to other supernatural entities, functioning much
like the cloud of mist that the gods surround themselves in to become undetectable.
</item 2>

<item 3>
Athanasius of Alexandria
After the death of the replacement bishop Gregory in 345, Constans used his influence to allow Athanasius to return to Alexandria in October 345, amidst the
enthusiastic demonstrations of the populace. This began a "golden decade" of peace and prosperity, during which time Athanasius assembled several documents
relating to his exiles and returns from exile in the Apology Against the Arians. However, upon Constans's death in 350, another civil war broke out, which left
pro-Arian Constantius as sole emperor. An Alexandria local council in 350 replaced (or reaffirmed) Athanasius in his see.
</item 3>

<item 4>
Florimond Claude, Comte de Mercy-Argenteau
He was in Paris during the turbulent years that led up to the French Revolution, and gave powerful aid to the finance ministers Loménie de Brienne and Necker.
In 1792, he became governor-general of the Austrian Netherlands, which had just been reduced to obedience by Austria. There, his ability and experience made him
a very successful ruler. Although at first in favor of moderate courses, Mercy-Argenteau supported the action of Austria in making war upon its former ally
after the outbreak of the French Revolution, and in July 1794, he was appointed Austrian ambassador to Britain, but he died a few days after his arrival in
London.
</item 4>

<item 5>
Apollo
The etymology of the name is uncertain. The spelling Ἀπόλλων (pronounced [a.pól.lɔːn] in Classical Attic) had almost superseded all other forms by the beginning
of the common era, but the Doric form Apellon (Ἀπέλλων), is more archaic, derived from an earlier *Ἀπέλjων. It probably is a cognate to the Doric month
Apellaios (Ἀπελλαῖος), and the offerings apellaia (ἀπελλαῖα) at the initiation of the young men during the family-festival apellai (ἀπέλλαι). According to some
scholars the words are derived from the Doric word apella (ἀπέλλα), which originally meant "wall," "fence for animals" and later "assembly within the limits of
the square."
</item 5>

<item 6>
Xhelal Bey Zogu
Prince Xhelal Bey Zogu (14 May 1881 in Castle Burgajet, Ottoman Empire – 26 February 1944 in Turkey) was a son of Xhemal Pasha Zogu ( 1860–1911) and Melek Zogu
(1860–1884). As Xhemal's eldest son, Zogu was expected to be selected over his half-brother Zog of Albania to lead the family and to inherit his hereditary
responsibilities as Governor of Mati; however, for unknown reasons, he was passed over. Prince Xhelal's "Bey" title derives from the Turkish title applied to
leaders or rulers during the Ottoman Empire with variations including Beyg, Begum, Bygjymi.
</item 6>

<item 7>
Hellenistic period
The Hellenistic period covers the period of ancient Greek (Hellenic) history and Mediterranean history between the death of Alexander the Great in 323 BC and
the emergence of the Roman Empire as signified by the Battle of Actium in 31 BC and the subsequent conquest of Ptolemaic Egypt the following year. At this time,
Greek cultural influence and power was at its peak in Europe, Africa and Asia, experiencing prosperity and progress in the arts, exploration, literature,
theatre, architecture, music, mathematics, philosophy, and science. For example, competitive public games took place, ideas in biology, and popular
entertainment in theaters. It is often considered a period of transition, sometimes even of decadence or degeneration, compared to the enlightenment of the
Greek Classical era. The Hellenistic period saw the rise of New Comedy, Alexandrian poetry, the Septuagint and the philosophies of Stoicism and Epicureanism.
Greek Science was advanced by the works of the mathematician Euclid and the polymath Archimedes. The religious sphere expanded to include new gods such as the
Greco-Egyptian Serapis, eastern deities such as Attis and Cybele and the Greek adoption of Buddhism.
</item 7>

<item 8>
Pinedjem I
Pinedjem I was the High Priest of Amun at Thebes in Ancient Egypt from 1070 to 1032 BC and the "de facto" ruler of the south of the country from 1054 BC. He was
the son of the High Priest Piankh. However, many Egyptologists today believe that the succession in the Amun priesthood actually ran from Piankh to Herihor to
Pinedjem I.
</item 8>

<item 9>
Battle of Preveza
The Battle of Preveza was a naval battle that took place on 28 September 1538 near Preveza in northwestern Greece between an Ottoman fleet and that of a
Christian alliance assembled by Pope Paul III in which the Ottoman fleet defeated the allies. It occurred in the same area in the Ionian Sea as the Battle of
Actium, 31 BC. It was one of the three largest sea battles that took place in the sixteenth century Mediterranean.
</item 9>

<item 10>
Hieronymus of Cardia
He wrote a history of the Diadochi and their descendants, encompassing the period from the death of Alexander to the war with Pyrrhus (323–272 BC), which is one
of the chief authorities used by Diodorus Siculus (xviii.–xx.) and also by Plutarch in his life of Pyrrhus.
</item 10>

<item 11>
Lord of the Flies (1990 film)
One night, as they sleep, the delusional Captain Benson wanders away from the boys and into the jungle, eventually making his way to a cave deep inland. Jack
brings all of his hunters to hunt in the jungle, leaving no one watching the fire. The fire goes out, preventing a passing helicopter from noticing them. Ralph
blames Jack for failing to keep it going. During the ensuing fight, Jack, tired of listening to Ralph and Piggy, leaves and forms his own camp, taking many of
the boys with him. As more and more boys defect to Jack's side, one of the younger boys, Larry, finds Captain Benson in the cave, mistakes him for a monster and
stabs him, and then tells the other boys. Jack and his second - in - command Roger (Gary Rule) then go to the cave's entrance and mistakes Captain Benson's
dying groans for the sounds of a monster.
</item 11>

<item 12>
Father of Frankenstein
Father of Frankenstein is a 1995 novel by Christopher Bram which speculates on the last days of the life of film director James Whale. Whale directed such
groundbreaking works as the 1931 "Frankenstein" and 1933's "The Invisible Man" and was a pioneer in the horror film genre.
</item 12>

<item 13>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 13>

<item 14>
Lorenzo Costa the Younger
Lorenzo Costa the Younger (1537–1583) was an Italian painter of the Renaissance period, active in his native city of Mantua.
</item 14>

<item 15>
Aragorn
2931 Death 1 March, F.A. 120 (age 210) Once Owned Andúril Ring of Barahir Sceptre of Annúminas Notable Aliases Elessar (Elfstone) Telcontar (``Strider '')
Thorongil (`` Eagle of the Star'') Estel (``Hope '') Family Spouse (s) Arwen Parentage Arathorn II and Gilraen; Elrond (foster father) Children Eldarion, at
least two daughters Other Notable Relations Isildur Anárion Elendil Elros Book Appearances The Fellowship of the Ring The Two Towers The Return of the King
Portrayed By Viggo Mortensen Major character in The Fellowship of the Ring The Two Towers The Return of the King Portrayals in adaptations The Lord of the
Rings: The Fellowship of the Ring (film) The Lord of the Rings: The Two Towers (film) The Lord of the Rings: The Return of the King (film)
</item 15>

<item 16>
Banquo
Lord Banquo / ˈbæŋkwoʊ /, the Thane of Lochaber, is a character in William Shakespeare's 1606 play Macbeth. In the play, he is at first an ally to Macbeth (both
are generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will
not be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered by two hired assassins;
Banquo's son, Fleance, escapes. Banquo's ghost returns in a later scene (Banquet Scene), causing Macbeth to react with alarm during a public feast.
</item 16>

<item 17>
Kir Fard
Kir Fard was an Armenian Roupenian nobleman who held the fortress of Kalonoros, later known as Alanya, until 1221, when it was besieged by the Seljuq Sultan
Alaeddin Keykubad I. He surrendered his fortress in exchange for the fief of Akşehir, and gave his daughter Hunat Hatun in marriage to Kayqubad, who later
fathered Kaykhusraw II.
</item 17>

<item 18>
Aeson
During Jason's absence, Pelias intended to kill Aeson. However, Aeson committed suicide by drinking bull's blood. His wife killed herself as well, and Pelias
murdered their infant son Promachus.
</item 18>

<item 19>
Grimaldo Canella
Grimaldo Canella (d. c. 1184) was the youngest son of Otto Canella and Consul of Genoa in 1162, 1170, and 1184. He later served as an ambassador to the Holy
Roman Empire of Frederick Barbarossa.
</item 19>

<item 20>
Leonhard Seppala
Leonhard Seppala was born in the village of Skibotn in Storfjord municipality, Troms county, Norway. He was the oldest-born child of father Isak Isaksson
Seppälä (of Swedish descent) and Anne Henriksdatter (of Finnish Norwegian Kven descent). His father's family name is of Finnish origin. When Seppala was two
years old, his family moved within Troms county to nearby Skjervøy municipality on the island of Skjervøya. While in Skjervøy, his father worked as a blacksmith
and fisherman, building up a relatively large estate. Seppala initially followed in his father's footsteps as both a blacksmith and a fisherman. However, he
emigrated to Alaska during the Nome gold rush of the 1900s. His friend Jafet Lindeberg had returned from Alaska and convinced Seppala to come to work for his
mining company in Nome.
</item 20>

<item 21>
Nick Bottom
Nick Bottom is a character in Shakespeare's "A Midsummer Night's Dream" who provides comic relief throughout the play. A weaver by trade, he is famously known
for getting his head transformed into that of a donkey by the elusive Puck. Bottom and Puck are the only two characters who converse with and progress the three
central stories in the whole play. Puck is first introduced in the fairies' story and creates the drama of the lovers' story by messing up who loves whom, and
places the donkey head on Bottom's in his story. Similarly, Bottom is performing in a play in his story intending it to be presented in the lovers' story, as
well as interacting with Titania in the fairies' story.
</item 21>

<item 22>
Aegialeus (King of Argos)
Aegialeus was identified as one of the Epigoni, who avenged their fathers' disastrous attack on the city of Thebes by retaking the city, by both Pausanias and
Hellanikos. While his father was the only one of the Seven Against Thebes who did not die in the battle, Aegialeus was the only one of the leaders of the
Epigoni who was killed when they retook the city. Laodamas, the son of Eteocles, killed him at Glisas, and he was buried at Pagae in Megaris. Adrastus died of
grief after his son's death, and Diomedes, Adrastus' grandson by his daughter Deipyle, succeeded him. Aegialeus' son was Cyanippus, who took the throne
following the exile of Diomedes. He was worshipped as a hero at Pegae in Megaris, and it was believed that his body had been conveyed thither from Thebes and
been buried there
</item 22>

<item 23>
Karl Urban
Karl - Heinz Urban (born 7 June 1972) is a New Zealand actor. He has played Julius Caesar and Cupid in Xena: Warrior Princess and Hercules: The Legendary
Journeys, Éomer in the second and third installments of Peter Jackson's The Lord of the Rings trilogy, Munder in Ghost Ship, Kirill in The Bourne Supremacy,
Black Hat in Priest, John Grimm in Doom, William Cooper in Red, Gavin in Pete's Dragon, Vincent in The Loft, Vaako in the second and third installments of the
Riddick film series, Dr. Leonard ``Bones ''McCoy in Star Trek, Star Trek Into Darkness and Star Trek Beyond, and Judge Dredd in Dredd. He won acclaim for his
performances in New Zealand films The Price of Milk and Out of the Blue. He also played the main character John Kennex in the short - lived television series
Almost Human. He plays Skurge in the 2017 Marvel Studios film Thor: Ragnarok.
</item 23>

<item 24>
Alboin
Alboin was probably born in the 530s in Pannonia, the son of Audoin and his wife, Rodelinda. She may have been the niece of King Theodoric and betrothed to
Audoin through the mediation of Emperor Justinian. Like his father, Alboin was raised a pagan, although Audoin had at one point attempted to gain Byzantine
support against his neighbours by professing himself a Christian. Alboin took as his first wife the Christian Chlothsind, daughter of the Frankish King
Chlothar. This marriage, which took place soon after the death of the Frankish ruler Theudebald in 555, is thought to reflect Audoin's decision to distance
himself from the Byzantines, traditional allies of the Lombards, who had been lukewarm when it came to supporting Audoin against the Gepids. The new Frankish
alliance was important because of the Franks' known hostility to the Byzantine empire, providing the Lombards with more than one option.
</item 24>

<item 25>
Porrex II
Porrex II was a legendary king of the Britons as recounted in Geoffrey of Monmouth's "Historia Regum Britanniae". His father was King Millus and he was
succeeded by his son, Cherin.
</item 25>

<item 26>
Barnabas
Although the date, place, and circumstances of his death are historically unverifiable, Christian tradition holds that Barnabas was martyred at Salamis, Cyprus,
in 61 AD. He is traditionally identified as the founder of the Cypriot Orthodox Church. The feast day of Barnabas is celebrated on June 11.
</item 26>

<item 27>
John the Hairy
Blessed John the Hairy (, also known as John the Merciful of Rostov) was a holy fool (Yurodivy), of the Russian Orthodox Church in the second half of the 16th
century. He endured a great many trials in his lifetime. "He did not have a permanent shelter, and at times took his rest at the house of his spiritual Father,
a priest at the church of the All-Holy, or with one of the aged widows."
</item 27>

<item 28>
Banquo
Lord Banquo , the Thane of Lochaber, is a character in William Shakespeare's 1606 play "Macbeth". In the play, he is at first an ally to Macbeth (both are
generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will not
be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered by two hired assassins;
Banquo's son, Fleance, escapes. Banquo's ghost returns in a later scene, causing Macbeth to react with alarm during a public feast.
</item 28>

<item 29>
Alexander Aris
Alexander Aris Myint San Aung (, ; born 12 April 1973) is an English civil rights activist. Alexander Aris is the elder son of Aung San Suu Kyi and Michael
Aris. He is also a grandson of Aung San, who achieved the Independence Of Myanmar (although he was assassinated in 1947, one year before the Independence)
</item 29>

<item 30>
Lionel Casson
Lionel Casson (July 22, 1914 – July 18, 2009) was a classicist, professor emeritus at New York University, and a specialist in maritime history. He earned his
B.A. in 1934 at New York University, and in 1936 became an assistant professor. He went on to earn his Ph.D. there in 1939. In 2005 he was awarded the
Archaeological Institute of America Gold Medal.
</item 30>

<item 31>
Marius Pontmercy
Marius Pontmercy () is a fictional character, one of the protagonists of Victor Hugo’s 1862 novel "Les Misérables". He is a young student, and the suitor of
Cosette. Believing Cosette lost to him, and determined to die, he joins the revolutionary association Friends of the ABC, which he associates with, but is not a
part of, as they take part in the 1832 June Rebellion. Facing death in the fight, his life is saved by Jean Valjean, and he subsequently weds Cosette, a young
woman whom Valjean had raised as his own.
</item 31>

<item 32>
Banquo
Lord Banquo / ˈbæŋkwoʊ /, the Thane of Lochaber, is a character in William Shakespeare's 1606 play Macbeth. In the play, he is at first an ally to Macbeth (both
are generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will
not be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered; Banquo's son, Fleance,
escapes. Banquo's ghost returns in a later scene, causing Macbeth to react with alarm during a public feast.
</item 32>

<item 33>
Giannis Poulopoulos
Poulopoulos sang regularly in a music hall in Plaka. He recorded four or five 45rpm disks for Columbia Records, which are now difficult to find as he soon
agreed to record for Lyra, for whom he recorded three songs by Mikis Theodorakis. In 1965 he was the first performer of four songs written by Manos Loïzos.
Around the same time he also had a successful hit with "Mi mu thymonis matia mou" (Don't be angry with me, my love) composed by Stavros Koujioumtzis.
</item 33>

<item 34>
Adafersaw Yenadu
Adefrsew Yenadu(1873 - 1950) was an army commander, a member of the nobility of the Ethiopian Empire, and a patriot.
</item 34>

<item 35>
Hellenistic period
Astronomers like Hipparchus (c. 190 – c. 120 BC) built upon the measurements of the Babylonian astronomers before him, to measure the precession of the Earth.
Pliny reports that Hipparchus produced the first systematic star catalog after he observed a new star (it is uncertain whether this was a nova or a comet) and
wished to preserve astronomical record of the stars, so that other new stars could be discovered. It has recently been claimed that a celestial globe based on
Hipparchus's star catalog sits atop the broad shoulders of a large 2nd-century Roman statue known as the Farnese Atlas. Another astronomer, Aristarchos of Samos
developed a heliocentric system.
</item 35>

<item 36>
Eldol
Eldol () is a legendary king of Britain in Geoffrey of Monmouth's c. 1136 work "Historia Regum Britanniae" ("The History of the Kings of Britain").
</item 36>

<item 37>
Alcidice
Alcidice (Ancient Greek: Ἀλκιδίκη) was in Greek mythology the daughter of Aleus, king of Arcadia. She married Salmoneus, king of Elis and bore a daughter, Tyro.
After her death Salmoneus married Sidero.
</item 37>

<item 38>
Auctor
Auctor is Latin for author or originator. The term is used in Scholasticism for a "renowned scholar", and in biological taxonomy for the scientist describing a
species or other taxon. The term is widely replaced by author in English-language works.
</item 38>

<item 39>
Cherin
Cherin was a legendary king of the Britons as recounted in Geoffrey of Monmouth's "Historia Regum Britanniae". His father was King Porrex II and he was
succeeded by his three sons in turn, Fulgenius, Edadus, and Andragius.
</item 39>

<item 40>
Codex Alexandrinus
The Codex Alexandrinus (London, British Library, MS Royal 1. D. V-VIII; Gregory-Aland no. A or 02, Soden δ 4) is a fifth-century manuscript of the Greek Bible,
containing the majority of the Septuagint and the New Testament. It is one of the four Great uncial codices. Along with the Codex Sinaiticus and the Vaticanus,
it is one of the earliest and most complete manuscripts of the Bible. Brian Walton assigned Alexandrinus the capital Latin letter A in the Polyglot Bible of
1657. This designation was maintained when the system was standardized by Wettstein in 1751. Thus, Alexandrinus held the first position in the manuscript list.
</item 40>

<item 41>
Giovanni Pisano
Born in Pisa, Giovanni Pisano was the son of the famous sculptor Nicola Pisano. He received his training in the workshop of his father and in 1265–1268 he
worked with his father on the pulpit in Siena Cathedral. His next major work with his father was the fountain "Fontana Maggiore" in Perugia (completed 1278).
Nicola Pisano is thought to have died either around 1278 or in 1284 when Giovanni took up residence in Siena. These first works were made in Nicola's style and
it is difficult to separate the contributions of the two artists. However the "Madonna with Child" can be attributed with certainty to Giovanni, showing a new
style with a certain familiarity between Mother and Child.
</item 41>

<item 42>
Jamieson Price
Jamieson Kent Price (born April 28, 1961) is an American voice actor, best known for his deep and booming voice for numerous anime and video games. He is known
as the voice of Largo the Black Lion in "Tales of the Abyss", Iron Tager from the "BlazBlue" series, the Count of Monte Cristo in "Gankutsuou", Ovan in
".hack//G.U.", and Galbalan, the main villain of "" and Milton Grimm from "Ever After High". Price also had a part in the 2000 movie "The Patriot".
</item 42>

<item 43>
Prince Prigio
Prince Prigio is a literary and comic fairy tale written by Andrew Lang in 1889, and illustrated by Gordon Browne. It draws in Lang's folklorist background for
many tropes.
</item 43>

<item 44>
Athanasius of Alexandria
With characteristic energy he set to work to re-establish the somewhat shattered fortunes of the orthodox party and to purge the theological atmosphere of
uncertainty. To clear up the misunderstandings that had arisen in the course of the previous years, an attempt was made to determine still further the
significance of the Nicene formularies. In the meanwhile, Julian, who seems to have become suddenly jealous of the influence that Athanasius was exercising at
Alexandria, addressed an order to Ecdicius, the Prefect of Egypt, peremptorily commanding the expulsion of the restored primate, on the ground that he had never
been included in the imperial act of clemency. The edict was communicated to the bishop by Pythicodorus Trico, who, though described in the "Chronicon
Athanasianum" (XXXV) as a "philosopher", seems to have behaved with brutal insolence. On 23 October the people gathered about the proscribed bishop to protest
against the emperor's decree; but Athanasius urged them to submit, consoling them with the promise that his absence would be of short duration.
</item 44>

<item 45>
Athanasius of Alexandria
However Cornelius Clifford places his birth no earlier than 296 and no later than 298, based on the fact that Athanasius indicates no first hand recollection of
the Maximian persecution of 303, which he suggests Athanasius would have remembered if he had been ten years old at the time. Secondly, the Festal Epistles
state that the Arians had accused Athanasius, among other charges, of not having yet attained the canonical age (30) and thus could not have been properly
ordained as Patriarch of Alexandria in 328. The accusation must have seemed plausible. The Orthodox Church places his year of birth around 297.
</item 45>

<item 46>
Virgil
In the Middle Ages, Virgil's reputation was such that it inspired legends associating him with magic and prophecy. From at least the 3rd century, Christian
thinkers interpreted Eclogues 4, which describes the birth of a boy ushering in a golden age, as a prediction of Jesus' birth. As such, Virgil came to be seen
on a similar level as the Hebrew prophets of the Bible as one who had heralded Christianity.
</item 46>

<item 47>
Catellus
Catellus () was a legendary king of the Britons, as recounted in Geoffrey of Monmouth's work "Historia Regum Britanniae". According to Geoffrey, he was the son
of King Gerennus and was succeeded by his son, Millus. In some versions of the "Brut y Brenhinedd", a series of Welsh versions of Geoffrey's "Historia",
Catellus is succeeded by his son Coel, who is then succeeded by his own son Porrex II.
</item 47>

<item 48>
Déagol
Déagol is a fictional character in J. R. R. Tolkien's legendarium. His story is related in "The Fellowship of the Ring", the first of three volumes comprising
Tolkien's most famous novel, "The Lord of the Rings", in the chapter "The Shadow of the Past".
</item 48>

<item 49>
Golden Fleece
In Greek mythology, the Golden Fleece (Greek: χρυσόμαλλον δέρας chrysómallon déras) is the fleece of the gold - haired winged ram, which was held in Colchis.
The fleece is a symbol of authority and kingship. It figures in the tale of the hero Jason and his crew of Argonauts, who set out on a quest for the fleece by
order of King Pelias, in order to place Jason rightfully on the throne of Iolcus in Thessaly. Through the help of Medea, they acquire the Golden Fleece. The
story is of great antiquity and was current in the time of Homer (eighth century BC). It survives in various forms, among which the details vary.
</item 49>

<item 50>
Neck Amphora by Exekias (Berlin F 1720)
The Neck Amphora by Exekias ia a neck amphora in the black figure style by the Attic vase painter and potter Exekias. It is found in the possession of the
Antikensammlung Berlin under the inventory number "F 1720" and is on display in the Altes Museum. It depicts Herakles' battle with the Nemean lion on one side
and the sons of Theseus on the other (their earliest appearance in Athenian art). The amphora could only be restored for the first time almost a hundred and
fifty years after its original discovery due to negligence and political difficulties.
</item 50>

<item 51>
Bible translations into Greek
The first known translation of the Bible into Greek is called the Septuagint (LXX; 3rd -- 1st centuries BC). The LXX was written in Koine Greek. It contains the
Hebrew Bible translated from Hebrew and Aramaic. It also includes several other documents which are considered to have differing levels of authority by various
Christian churches. Some of these other documents are believed to have been written originally in Greek.
</item 51>

<item 52>
Alexandria Bucephalous
Alexandria Bucephalous (also variously known as Alexandria Bucephalus, Alexandria Bucephala, Bucephala, or Bucephalia), was a city founded by Alexander the
Great in memory of his beloved horse Bucephalus. Founded in May 326 BC, the town was located on the Hydaspes (Jhelum River), east of the Indus River. Bucephalus
had died after the Battle of the Hydaspes in 326 BC. The garrison was settled with Greek and Iranian veterans and Pauravas locals. It had large dockyards,
suggesting it was intended as a center of commerce.
</item 52>

<item 53>
Manu Bennett
Jonathan Manu Bennett (born 10 October 1969) is a New Zealand - Australian actor. He is primarily known for portraying characters in epic fantasy works, such as
Crixus in the TV series Spartacus, Allanon in The Shannara Chronicles, Slade Wilson / Deathstroke in Arrow, and Azog the Defiler in the Hobbit film trilogy.
</item 53>

<item 54>
Lord Borthwick
Alexander Nisbet relates that "the first of this ancient and noble family came from Hungary to Scotland, in the retinue of Queen Margaret, in the reign of
Malcolm Canmore, "anno Domini" 1057. A Thomas de Borthwick is mentioned in a charter of Sir Robert Lauder of Quarrelwood, in the reign of King Alexander II."
</item 54>

<item 55>
Isildur
Isildur is a fictional character in J. R. R. Tolkien's legendarium. He appears in the author's books "The Lord of the Rings", "The Silmarillion", and
"Unfinished Tales".
</item 55>

<item 56>
Alejandro Llorente y Lannas
Alejandro Llorente y Lannas (Cádiz, Spain, 1814 – Madrid, Spain, 30 December 1901) was a Spanish politician, writer, journalist and historian who served as
Minister of State in 1864, in a cabinet headed by Ramón María Narváez, 1st Duke of Valencia. He was a Knight of the Golden Fleece and Knight Grand Cross of the
Order of Charles III.
</item 56>

<item 57>
Francisco de Orellana
Francisco de Orellana (; 1511 – November 1546) was a Spanish explorer and conquistador. He completed the first known navigation of the entire length of the
Amazon River, which initially was named "Rio de Orellana." He also founded the city of Guayaquil in what is now Ecuador.
</item 57>

<item 58>
Alboin
However, the "Prosopography of the Later Roman Empire" interprets events and sources differently, believing that Alboin married Chlothsind when already a king
in or shortly before 561, the year of Chlothar's death.
</item 58>

<item 59>
Hymn to Liberty
The ``Hymn to Liberty ''or`` Hymn to Freedom'' (Greek: Ύμνος εις την Ελευθερίαν, Ýmnos is tin Eleftherían pronounced (ˈimnos is tin elefθeˈrian), also Greek:
Υμνος προς την Ελευθερίαν Ýmnos pros tin Eleftherían pronounced (ˈim. nos pros tin elefθe'ri.an)) is a poem written by Dionysios Solomos in 1823 that consists
of 158 stanzas, which is used as the national anthem of Greece and Cyprus. It was set to music by Nikolaos Mantzaros, and is the longest national anthem in the
world by length of text. In 1865, the first three stanzas (and later the first two) officially became the national anthem of Greece and, from 1966, also that of
the Republic of Cyprus.
</item 59>

<item 60>
Greeks
Notable Greek seafarers include people such as Pytheas of Marseilles, Scylax of Caryanda who sailed to Iberia and beyond, Nearchus, the 6th century merchant and
later monk Cosmas Indicopleustes (Cosmas who sailed to India) and the explorer of the Northwestern passage Juan de Fuca. In later times, the Romioi plied the
sea-lanes of the Mediterranean and controlled trade until an embargo imposed by the Roman Emperor on trade with the Caliphate opened the door for the later
Italian pre-eminence in trade.
</item 60>

<item 61>
Project Daedalus
Project Daedalus was a study conducted between 1973 and 1978 by the British Interplanetary Society to design a plausible unmanned interstellar spacecraft.
Intended mainly as a scientific probe, the design criteria specified that the spacecraft had to use existing or near-future technology and had to be able to
reach its destination within a human lifetime. Alan Bond led a team of scientists and engineers who proposed using a fusion rocket to reach Barnard's Star 5.9
light years away. The trip was estimated to take 50 years, but the design was required to be flexible enough that it could be sent to any other target star.
</item 61>

<item 62>
Helen Vlachos
Helen Vlachos was the daughter, and only child, of Georgios Vlachos, who founded "Kathimerini", one of Greece's premier newspapers, in 1919. She worked as a
journalist in her father's newspaper and covered the Berlin Olympics in 1936. During World War II, her father refused to cooperate with the Nazi occupation
government and closed down "Kathimerini". During the war she worked as a nurse.
</item 62>

<item 63>
Tom Hagen
Thomas ``Tom ''Hagen is a fictional character in Mario Puzo's novel Godfather and Francis Ford Coppola's films The Godfather and The Godfather Part II. He is
portrayed by Robert Duvall in the films.
</item 63>

<item 64>
Tintin and the Golden Fleece
Tintin and the Golden Fleece (in the original French, "Tintin et le Mystère de La Toison d'or", meaning "Tintin and the Mystery of the Golden Fleece") is a film
first released in France on 6 December 1961. Featuring characters from "The Adventures of Tintin" comic book series written and drawn by the Belgian
writer-artist Hergé, it was a live-action film with actors made-up to look like the characters and featured an original storyline not based on any of the books.
</item 64>

<item 65>
Vibullia Alcia Agrippina
Herodes Atticus with his wife, the Roman Aristocrat Aspasia Annia Regilla, had erected a great outdoor nymphaeum (a monumental fountain) at Olympia, Greece. The
monumental fountain features statues and honors members of the ruling imperial family, relatives of Herodes Atticus and his wife. Among the statues is a statue
of Vibullia. The statue bust of Vibullia is on display at the Archaeological Museum of Olympia.
</item 65>

<item 66>
Crimthann mac Fidaig
Crimthann Mór, son of Fidach , also written Crimthand Mór, was a semi-mythological king of Munster and High King of Ireland of the 4th century. He gained
territory in Britain and Gaul, but died poisoned by his sister Mongfind. It is possible that he was also recognised as king of Scotland or Alba. As his Gaelic
name means fox, Crimthand Mór mac Fidaig becomes Great Fox, son of Woodsman (Fidach) in English. This Crimthann is to be distinguished from two previous High
Kings of Ireland of the same name, two Kings of Leinster, and another King of Munster, among others. Importantly, he is included in the Baile Chuinn
Chétchathaig (summary), and is thus the last High King of Ireland from Munster until Brian Bóruma, over six hundred years later.
</item 66>

<item 67>
Pyrrhic victory
"Pyrrhic victory" is named after King Pyrrhus of Epirus, whose army suffered irreplaceable casualties in defeating the Romans at the Battle of Heraclea in 280
BC and the Battle of Asculum in 279 BC, during the Pyrrhic War. After the latter battle, Plutarch relates in a report by Dionysius:
</item 67>

<item 68>
Tiberius Coruncanius
Tiberius Coruncanius (died 241 BC) was a consul of the Roman Republic in 280 BC. As a military commander in that year and the following, he was known for the
battles against Pyrrhus of Epirus that led to the expression "Pyrrhic victory". He was the first plebeian Pontifex Maximus, and possibly the first teacher of
Roman law to offer public instruction.
</item 68>

<item 69>
Pedro Ferrero
Pedro Ferrero (born 21 March 1939) is a sailor from Argentina. Ferrero represented his country at the 1972 Summer Olympics in Kiel. Ferrero took 22nd place in
the Soling with Ricardo Boneo as helmsman and Héctor Campos as fellow crew member. Ferrero second appearance was during the 1976 Summer Olympics in Kingston.
Ferrero took 20th place in the Soling as helmsman with Andrés Robinson and Jorge Rão as fellow crew members. In the 1984 Summer Olympics in Long Beach,
California, Ferrero took 13th place in the Soling as helmsman with Alberto Llorens and Carlos Sanguinetti as fellow crew members. Ferrero his final Olympic
appearance came at the 1988 Summer Olympics in Pusan, Ferrero took 9th place in the Soling with Santiago Lange as helmsman and Raúl Lena as fellow crew member.
</item 69>

<item 70>
King Arthur
The historical basis for the King Arthur legend has long been debated by scholars. One school of thought, citing entries in the Historia Brittonum (History of
the Britons) and Annales Cambriae (Welsh Annals), sees Arthur as a genuine historical figure, a Romano - British leader who fought against the invading Anglo -
Saxons some time in the late 5th to early 6th century. The Historia Brittonum, a 9th - century Latin historical compilation attributed in some late manuscripts
to a Welsh cleric called Nennius, contains the first datable mention of King Arthur, listing twelve battles that Arthur fought. These culminate in the Battle of
Badon, where he is said to have single - handedly killed 960 men. Recent studies, however, question the reliability of the Historia Brittonum.
</item 70>

<item 71>
Leo Harris
Leo A. Harris (August 6, 1904 – April 22, 1990) was an American athlete, coach, and athletic director. He played college football at Stanford University,
coached football and basketball at Fresno State College, and was the first athletic director for the University of Oregon, bringing success to a financially
troubled system. He was also known for his handshake deal with Walt Disney that permitted the University of Oregon to use the likeness of Donald Duck as the
basis for its mascot, the Oregon Duck.
</item 71>

<item 72>
Greeks
In Homer's Iliad, the names Danaans (or Danaoi: Δαναοί) and Argives (Argives: Αργείοι) are used to designate the Greek forces opposed to the Trojans. The myth
of Danaus, whose origin is Egypt, is a foundation legend of Argos. His daughters Danaides, were forced in Tartarus to carry a jug to fill a bathtub without a
bottom. This myth is connected with a task that can never be fulfilled (Sisyphos) and the name can be derived from the PIE root *danu: "river". There is not any
satisfactory theory on their origin. Some scholars connect Danaans with the Denyen, one of the groups of the sea peoples who attacked Egypt during the reign of
Ramesses III (1187-1156 BCE). The same inscription mentions the Weshesh who might have been the Achaeans. The Denyen seem to have been inhabitants of the city
Adana in Cilicia.
</item 72>

<item 73>
Jack McFarland
In season three, Jack undertakes a search for his biological father, which ends when he discovers that his father died several years back. Jack does, however,
meet Elliot (Michael Angarano), his own biological son, whom he fathered by depositing at a sperm bank as a teenager so that he could buy a leather jacket. He
later discovers that the boy's mother Bonnie (Rosie O'Donnell) is a lesbian; she was a nurse at the sperm bank who stole Jack's deposit and was inseminated with
it.
</item 73>

<item 74>
Magnus Fiennes
Magnus Fiennes was born in Suffolk, England in 1965, a son of photographer Mark Fiennes and novelist Jennifer Lash. He married Maya Docik in 1995, and they have
two daughters. One of six siblings, he is brother to actors Ralph Fiennes and Joseph Fiennes, and film makers Sophie Fiennes and Martha Fiennes. Another
brother, Jacob, is a conservationist. His foster brother, Michael Emery, is an archaeologist.
</item 74>

<item 75>
Hellenistic period
The worship of dynastic ruler cults was also a feature of this period, most notably in Egypt, where the Ptolemies adopted earlier Pharaonic practice, and
established themselves as god-kings. These cults were usually associated with a specific temple in honor of the ruler such as the Ptolemaieia at Alexandria and
had their own festivals and theatrical performances. The setting up of ruler cults was more based on the systematized honors offered to the kings (sacrifice,
proskynesis, statues, altars, hymns) which put them on par with the gods (isotheism) than on actual belief of their divine nature. According to Peter Green,
these cults did not produce genuine belief of the divinity of rulers among the Greeks and Macedonians. The worship of Alexander was also popular, as in the long
lived cult at Erythrae and of course, at Alexandria, where his tomb was located.
</item 75>

<item 76>
The Foresters
The Foresters or, Robin Hood and Maid Marian is a play written by Alfred Tennyson and first produced with success in New York in 1892. A set of incidental music
in nine movements was composed for the play by Arthur Sullivan.
</item 76>

<item 77>
Greece
The following era was marked by instability, as over 1.5 million propertyless Greek refugees from Turkey had to be integrated into Greek society. Because the
term "Greeks" in the exchange was based on religion Cappadocian Greeks, Pontian Greeks, and non Greek followers of Greek Orthodoxy were all subject to the
exchange as well. Many of these refugees couldn't even speak the language, and were from alien environments, such as the case of the non Greeks and
Cappadocians. The refugees also made a dramatic post war population boost, as the amount of refugees was more than a quarter of Greece's prior population. The
task was undertaken by settling the Pontians and Cappadocians in the Macedonian mountains, where they would adapt better, and settling the Demotic speakers and
non Greeks in the Greek Isles and cities, where they were already adapted to.
</item 77>

<item 78>
Thomas Cavendish
Sir Thomas Cavendish (19 September 1560 – May 1592) was an English explorer and a privateer known as "The Navigator" because he was the first who deliberately
tried to emulate Sir Francis Drake and raid the Spanish towns and ships in the Pacific and return by circumnavigating the globe. While members of Magellan's,
Loaisa's, Drake's, and Loyola's expeditions had preceded Cavendish in circumnavigating the globe, it had not been their intent at the outset. His first trip and
successful circumnavigation made him rich from captured Spanish gold, silk and treasure from the Pacific and the Philippines. His richest prize was the captured
600 ton sailing ship the Manila Galleon "Santa Ana" (also called "Santa Anna"). He was knighted by Queen Elizabeth I of England after his return. He later set
out for a second raiding and circumnavigation trip but was not as fortunate and died at sea at the age of 31.
</item 78>

<item 79>
Prospero Gallinari
Prospero Gallinari (1 January 1951 – 14 January 2013), also known as "Gallo" (i.e. "rooster"), was an Italian terrorist, a member of the Red Brigades (BR) in
the 1970s and 1980s.
</item 79>

<item 80>
Polemon II of Pontus
Polemon II's father died in 8 BC. His mother then married King Archelaus of Cappadocia, and the family had moved to Cappadocia, where Polemon II was raised,
along with his siblings, at the court of his stepfather. Archelaus died in 17, whereupon Polemon II and his mother moved back to Pontus. From 17 until 38,
Polemon II lived as a private citizen in Pontus and assisted his mother in the administration of their realm. When his mother died in 38, Polemon II succeeded
his mother as the sole ruler of Pontus, Colchis and Cilicia.
</item 80>

<item 81>
Jason and the Argonauts (1963 film)
Men from all over Greece compete for the honor. Because their ship is named the Argo after her builder, Argus (Laurence Naismith), the crew are dubbed the
Argonauts. Among them are Hercules (Nigel Green), Hylas (John Cairney), and Acastus (Gary Raymond), the son of Pelias, sent by his father to sabotage the
voyage.
</item 81>

<item 82>
Athanasius of Alexandria
Conflict with Arius and Arianism as well as successive Roman emperors shaped Athanasius's career. In 325, at the age of 27, Athanasius began his leading role
against the Arians as his bishop's assistant during the First Council of Nicaea. Roman emperor Constantine the Great had convened the council in May–August 325
to address the Arian position that the Son of God, Jesus of Nazareth, is of a distinct substance from the Father. Three years after that council, Athanasius
succeeded his mentor as archbishop of Alexandria. In addition to the conflict with the Arians (including powerful and influential Arian churchmen led by
Eusebius of Nicomedia), he struggled against the Emperors Constantine, Constantius II, Julian the Apostate and Valens. He was known as "Athanasius Contra
Mundum" (Latin for Athanasius Against the World).
</item 82>

<item 83>
Hellenistic period
Antigonus II, a student of Zeno of Citium, spent most of his rule defending Macedon against Epirus and cementing Macedonian power in Greece, first against the
Athenians in the Chremonidean War, and then against the Achaean League of Aratus of Sicyon. Under the Antigonids, Macedonia was often short on funds, the
Pangaeum mines were no longer as productive as under Philip II, the wealth from Alexander's campaigns had been used up and the countryside pillaged by the
Gallic invasion. A large number of the Macedonian population had also been resettled abroad by Alexander or had chosen to emigrate to the new eastern Greek
cities. Up to two thirds of the population emigrated, and the Macedonian army could only count on a levy of 25,000 men, a significantly smaller force than under
Philip II.
</item 83>

<item 84>
Paul Leo
Paul Leo was the youngest son of the Classical Philologist Friedrich Leo (1851-1914) and Cécile Leo née Hensel (1858-1928). Both parents came from families who
were assimilated German Jews, having converted to Lutheranism in the early 19th century. After the death of their father, the family lived in reduced
circumstances that were made worse by the Depression of the 1920s.
</item 84>

<item 85>
Artystone
Artystone (Greek Ἀρτυστώνη "Artystone"; Elamite "Ir-taš-du-na", "Ir-da-iš-du-na"; from Old Persian *"Artastūnā", "pillar of Arta, the deified true") was a
Persian princess, daughter of king Cyrus the Great, and sister or half-sister of Cambyses II, Atossa and Smerdis (Bardiyā). Along with Atossa and her niece
Parmys, Artystone married king Darius I. It is argued that by marrying the female offspring of Cyrus, the founder of the empire, the new king aimed to prevent
his rule from being contested.
</item 85>

<item 86>
The Bacchanal of the Andrians
The Bacchanal of the Andrians is an oil painting by Titian. It is signed ".[aciebat]" and is dated to 1523–1526.
</item 86>

<item 87>
Greeks
Danuna". It is also possible that the name Danaans is pre-Greek. A country Danaja with a city Mukana (propaply: Mycenea) is mentioned in inscriptions from Egypt
from Amenophis III (1390-1352 BC), Thutmosis III (1437 BC).
</item 87>

<item 88>
Excalibur
In Arthurian romance, a number of explanations are given for Arthur's possession of Excalibur. In Robert de Boron's Merlin, the first tale to mention the
``sword in the stone ''motif, Arthur obtained the British throne by pulling a sword from an anvil sitting atop a stone that appeared in a churchyard on
Christmas Eve. In this account, the act could not be performed except by`` the true king,'' meaning the divinely appointed king or true heir of Uther Pendragon.
This sword is thought by many to be the famous Excalibur, and its identity is made explicit in the later Prose Merlin, part of the Lancelot - Grail cycle. This
version also appears in the 1938 Arthurian novel The Sword in the Stone by British author T.H. White, and the Disney adaptation. They both quote the line from
Thomas Malory in the 15th century; ``Whoso Pulleth Out This Sword of this Stone and Anvil, is Rightwise King Born of all England ''. The challenge of drawing a
sword from a stone also appears in the Arthurian legends of Galahad, whose achievement of the task indicates that he is destined to find the Holy Grail,
</item 88>

<item 89>
Crucifixion of Jesus
An early non-Christian reference to the crucifixion of Jesus is likely to be Mara Bar-Serapion's letter to his son, written sometime after AD 73 but before the
3rd century AD. The letter includes no Christian themes and the author is presumed to be a pagan. The letter refers to the retributions that followed the unjust
treatment of three wise men: Socrates, Pythagoras, and "the wise king" of the Jews. Some scholars see little doubt that the reference to the execution of the
"king of the Jews" is about the crucifixion of Jesus, while others place less value in the letter, given the possible ambiguity in the reference.
</item 89>

<item 90>
Aragorn
Aragorn II, son of Arathorn is a fictional character from J. R. R. Tolkien's legendarium. He is one of the main protagonists of "The Lord of the Rings". Aragorn
was a Ranger of the North, first introduced with the name Strider at Bree, as the Hobbits continued to call him throughout "The Lord of the Rings". He was
eventually revealed to be the heir of Isildur and rightful claimant to the thrones of Arnor and Gondor. He was also a confidant of Gandalf and an integral part
of the quest to destroy the One Ring and defeat the Dark Lord Sauron.
</item 90>

<item 91>
Peredurus
Peredurus () is a legendary king of the Britons in Geoffrey of Monmouth's pseudohistorical chronicle "Historia Regum Britanniae". According to Geoffrey, he was
the youngest son of King Morvidus and brother of Gorbonianus, Archgallo, Elidurus, and Ingenius.
</item 91>

<item 92>
Aragorn
Aragorn Middle - Earth character Full Name Aragorn II Elessar Telcontar Race Men Gender Male Kingdoms and Cultures Reunited Kingdom Dúnedain House of Isildur
Númenórean Title (s) King of the Reunited Kingdom Birth 1 March, T.A. 2931 Death 1 March, F.A.
</item 92>

<item 93>
Greeks
The Denyen seem to have been inhabitants of the city Adana in Cilicia. Pottery similar to that of Mycenae itself has been found in Tarsus of Cilicia and it
seems that some refugees from the Aegean went there after the collapse of the Mycenean civilization. These Cilicians seem to have been called Dananiyim, the
same word as Danaoi who attacked Egypt in 1191 BC along with the Quaouash (or Weshesh) who may be Achaeans. They were also called Danuna according to a Hittite
inscription and the same name is mentioned in the Amarna letters. Julius Pokorny reconstructs the name from the PIE root da:-: "flow, river", da:-nu: "any
moving liquid, drops", da: navo "people living by the river, Skyth. nomadic people (in Rigveda water-demons, fem.Da:nu primordial goddess), in Greek Danaoi,
Egypt. Danuna". It is also possible that the name Danaans is pre-Greek.
</item 93>

<item 94>
Greeks
Greek surnames were widely in use by the 9th century supplanting the ancient tradition of using the father’s name, however Greek surnames are most commonly
patronymics. Commonly, Greek male surnames end in -s, which is the common ending for Greek masculine proper nouns in the nominative case. Exceptionally, some
end in -ou, indicating the genitive case of this proper noun for patronymic reasons. Although surnames in mainland Greece are static today, dynamic and changing
patronymic usage survives in middle names where the genitive of father's first name is commonly the middle name (this usage having been passed on to the
Russians). In Cyprus, by contrast, surnames follow the ancient tradition of being given according to the father’s name. Finally, in addition to Greek-derived
surnames many have Latin, Turkish and Italian origin.
</item 94>

<item 95>
History of Rome
After 650 BC, the Etruscans became dominant in Italy and expanded into north - central Italy. Roman tradition claimed that Rome had been under the control of
seven kings from 753 to 509 BC beginning with the mythical Romulus who was said to have founded the city of Rome along with his brother Remus. The last three
kings were said to be Etruscan (at least partially) -- namely Tarquinius Priscus, Servius Tullius and Tarquinius Superbus. (Priscus is said by the ancient
literary sources to be the son of a Greek refugee and an Etruscan mother.) Their names refer to the Etruscan town of Tarquinia.
</item 95>

<item 96>
Gomer
Gomer (גֹּמֶר, Standard Hebrew "Gómer", Tiberian Hebrew "Gōmer", ; ) was the eldest son of Japheth (and of the Japhetic line), and father of Ashkenaz, Riphath,
and Togarmah, according to the "Table of Nations" in the Hebrew Bible (Genesis 10).
</item 96>

<item 97>
Al Neri
Albert ``Al ''Neri is a fictional character appearing in Mario Puzo's novel The Godfather and Francis Ford Coppola's trilogy of films based on it. In all three
motion pictures, he is portrayed by actor Richard Bright. He functions as Michael Corleone's personal enforcer and assassin.
</item 97>

<item 98>
Herodes Atticus
Herodes Atticus (, "Hērōidēs ho Attikos"; 177), or Atticus Herodes, was a distinguished and rich Greek aristocrat and sophist who served as a Roman senator.
Appointed consul at Rome in 143, he was the first Greek to hold the rank of "consul ordinarius", as opposed to "consul suffectus". In Latin, his full name was
given as Lucius Vibullius Hipparchus Tiberius Claudius Atticus Herodes (). According to Philostratus, Herodes Atticus was a notable proponent of the Second
Sophistic. M.I. Finley described Herodes Atticus as "patron of the arts and letters (and himself a writer and scholar of importance), public benefactor on an
imperial scale, not only in Athens but elsewhere in Greece and Asia Minor, holder of many important posts, friend and kinsman of emperors."
</item 98>

<item 99>
Dione (mythology)
Dione (; "Dios" "She-Zeus" or "dios" "divine one") is the name of four women in ancient Greek mythology, and one in the Phoenician religion described in the
"Sanchuniathon". "Dione" is translated as "Goddess", and given the same etymological derivation as the names "Zeus", "Diana", et al. Very little information
exists about these nymphs or goddesses, although at least one is described as beautiful and is sometimes associated with water or the sea. Perhaps this same one
was worshiped as a mother goddess who presided over the oracle at Dodona, Greece and was called the mother of Aphrodite.
</item 99>

<item 100>
Epigoni
In Greek mythology, Epigoni (; from , meaning "offspring") are the sons of the Argive heroes who had fought and been killed in the first Theban war, the subject
of the "Thebaid", in which Polynices and six allies (the Seven Against Thebes) attacked Thebes because Polynices' brother, Eteocles, refused to give up the
throne as promised. The second Theban war, also called the war of the Epigoni, occurred ten years later, when the Epigoni, wishing to avenge the death of their
fathers, attacked Thebes.
</item 100>
=== END ITEM id=56a0e06aa651a0b8 ===
