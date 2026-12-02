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

=== ITEM id=56b03109625c6e47 ===
Gold sentences and facts:
Sentence 0: Research shows that even a small reduction in sleep has been shown to impact your immune system, however.
  Fact 0.0: Research shows that even a small reduction in sleep has been shown to impact the immune system
Sentence 1: “This sex difference in insomnia emerges after puberty, suggesting that hormonal differences such as menstruation, pregnancy and menopause may be the cause of this increased risk in women,” Dr Browning says.
  Fact 1.0: Dr Browning says the sex difference in insomnia emerges after puberty
  Fact 1.1: Dr Browning suggests hormonal differences such as menstruation, pregnancy and menopause may be the cause of the increased risk in women

Retrieved items:
<item 1>
Cannabis use in pregnancy linked to small birth size, other poor outcomes (Live Science: The Most Interesting Articles, 2023-12-13T17:21:53+00:00)
Fortunately, based on the current study's data, "stillbirth is a rare outcome," Metz emphasized. Its risk just warrants further study in larger groups.

The current study has other limitations. For instance, the molecules in the frozen urine samples may have degraded somewhat over the years, although they were
stored appropriately. The way people used cannabis is also unknown, so it's unclear if inhaling or taking edibles would come with different levels of risk, for
example.

And again, the study's design allows a link to be drawn between cannabis and pregnancy outcomes, but it can't say whether or how the drug actually caused the
outcomes.

That said, "I think this lends more evidence to the idea that there are potential risks, and really talk to patients about alternative methods of treating
whatever it is they're hoping to treat with cannabis," Metz told JAMA in a podcast interview .
</item 1>

<item 2>
‘Zoom fatigue’ is common struggle for remote workers. Here’s how to handle it, according to experts (FOX News - Health, 2023-12-01T11:25:35+00:00)
CAN YOU AVOID END-OF-THE-YEAR CAREER BURNOUT? JOB EXPERTS REVEAL SECRETS

Corcoran agreed, noting that many report feeling livelier, happier and more active during in-person meetings.

"Because video platforms artificially limit our perspective, we miss the cues we’re used to from live, in-person interactions," she told Fox News Digital.

"As social beings, we’re highly attuned to these cues, and it takes more work for us to look for and process them in the virtual environment, leading to the
fatigue we experience."

Even beyond the workplace, Elliott noted that people are using video in more personal contexts than ever before, such as sharing reels on social media and
calling loved ones on FaceTime.

"Because video platforms artificially limit our perspective, we miss the cues we’re used to from live, in-person interactions."

"This can further exacerbate the problem if you're already spending a significant portion of your day on Zoom," he said.
</item 2>

<item 3>
Sleepy tea, counting backwards and dense earplugs: Inside the lives of insomniacs (The Independent - Life and Style, 2023-10-01T08:55:56+00:00)
“At this point, you’re no longer worried about the traumatic incident; you’re now worried about not being able to sleep.” It’s a self-fulfilling prophecy.

Social media consultant and mother of two, Amy Fieldhouse-Downes, started suffering from insomnia after the birth of her second son in 2019. She believes the
affliction was rooted in anxiety. “If you Google how to go to sleep, I’ve probably tried everything on there,” she says. “Going to bed earlier, going to bed
later, meditations that would get cut off by an advert, lavender products, sleep cream, eye masks, Sominex sleep tablets. And I even used it as an excuse to
have a few glasses of wine.” It wasn’t until she tried sleeping with specialised earplugs that she was finally able to get some rest.
</item 3>

<item 4>
When do the clocks change in 2023? (The Independent - Life and Style, 2023-10-24T05:50:17+00:00)
Many people are concerned about spiking energy bills this winter (Getty/iStock)

During winter, evening energy demand peaks between 5pm and 7pm, with UK households potentially facing three-hour power cuts this winter, the National Grid has
warned, due to a shortage of gas.

“We are no longer in an energy crisis in Europe but an energy war and, dependent on weather conditions this winter, it is very likely we may need to start
rationing energy very seriously to avoid bigger energy issues in December and January when gas reserves start to run low,” adds Professor Foley.

“There is no doubt that by foregoing the DST in winter we would save a lot of energy, reduce our bills and carbon emissions during this energy war, especially
during a cost of living crisis.”

Fewer road accidents

The Royal Society for the Prevention of Accidents (RoSPA) has called for the abolition of DST, arguing that turning the clocks back increases the risk of road
accidents, due to more people driving during darker winter months.
</item 4>

<item 5>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
The researchers hope that these findings will lead to human trials.

The goal is to obtain funding to start a pilot study of patients next year.

"Accessible interventions like this have great translational potential, as they are available and are usually very well-tolerated," Desplats said.

The goal is to obtain funding to start a pilot study of patients next year.

"This may have special importance for the elderly , as time-restricted eating does not require limitation in calories or change in the diet, but may offer
important benefits ranging from metabolic and sleep regulation to potential cognitive improvement."

TIME-RESTRICTED EATING NO MORE BENEFICIAL THAN CALORIC RESTRICTION IN OBESE PATIENTS, STUDY SAYS

Adopting a new dietary pattern should not be a replacement for medical care , however, as Desplats emphasized the importance of patients' discussions about
options with their clinicians.
</item 5>

<item 6>
‘Zoom fatigue’ is common struggle for remote workers. Here’s how to handle it, according to experts (FOX News - Health, 2023-12-01T11:25:35+00:00)
CLICK HERE TO SIGN UP FOR OUR HEALTH NEWSLETTER

"Whenever you’re able, suggest audio-only meetings that don’t require screens so people can do things they would naturally do in an in-person setting, like move
around or look out a window," she advised.

"Walking away from our screens can reduce the urge to multitask, reduce eye fatigue and increase our capacity to move around."

Turning off the self-view option can also be helpful, Corcoran said — "it can be particularly distracting and draining because we’re not used to seeing our own
images so much."

As the use of video platforms is still relatively new for many professionals, Corcoran noted that the long-term effects aren’t yet known.

CLICK HERE TO GET THE FOX NEWS APP

"That being said, we know that constant feelings of fatigue, exhaustion and physical strain or tension do correlate with negative mental health outcomes," she
said.

"It’s important to take steps to reduce Zoom fatigue before it leads to things like chronic stress or burnout."
</item 6>

<item 7>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
Joseph Antoun, CEO and chairman of the nutritech company L-Nutra in California, was also involved in the USC study.

"In these studies, mice fed the fasting-mimicking diet showed improved cognitive performance, motor learning and both short- and long-term memory, and promoted
the growth of new neurons in the brain," he told Fox News Digital via email.

"Fasting-mimicking diets have the potential to drastically reduce many aging and disease risk factors by reducing neuroinflammation or superoxide production in
the brain."

Fasting can help the brain function in a myriad of ways, said Antoun.

"Fasting decreases pro-aging factors that are secreted after we eat, which can slow down the aging of the brain," he told Fox News Digital in an emailed
statement.

Time-restricted eating can also improve the quality of sleep, he noted, which can help the brain recover better.
</item 7>

<item 8>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
“No solo necesitamos entender mejor dónde hace calor, sino también cuáles son los factores socioeconómicos para los habitantes de esas zonas”, dijo Whitely
Binder. “Podemos comenzar a analizar lo que hay en las islas de calor y utilizarlo para comenzar a informar las decisiones políticas que vamos a tomar”.

—Rebecca Owen (@beccapox), Escritora de ciencia

This translation by Nel Rodriguez Sepulveda was made possible by a partnership with Planeteando. Esta traducción fue posible gracias a una asociación con
Planeteando.

This news article is included in our ENGAGE resource for educators seeking science news for their classroom lessons. Browse all ENGAGE articles , and share with
your fellow educators how you integrated the article into an activity in the comments section below.

Text © 2023. The authors. CC BY-NC-ND 3.0

Except where otherwise noted, images are subject to copyright.
</item 8>

<item 9>
After losing her leg to the flu, Virginia woman urges people to get vaccinated: ‘Don’t waste time’ (FOX News - Health, 2023-10-18T07:45:47+00:00)
For most of the millions of people who get the flu each year in the U.S., the virus brings a few days of fever, body aches and weakness before it goes away.

But for some, the influenza virus can lead to severe illness, hospitalization — even death.

Allison Miller knows these risks all too well. This year marks a decade since serious complications from the flu led to a life-changing loss for the
Virginia-based communications director.

HAVE A COLD OR FLU? HERE'S HOW TO KNOW IF YOU CAN STILL WORK OUT: ‘USE THE NECK CHECK’

At age 33, Miller was a healthy young woman when she came down with a sore throat and headache.

When her symptoms got worse, she went into urgent care for a chest X-ray, but it showed nothing alarming.

"It looked like it was just some sort of run-of-the-mill stuff — they gave me some prescription cough syrup and said to let them know if it got worse," she said
in an interview with Fox News Digital.
</item 9>

<item 10>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
The article is well worth a read, to figure out in which circumstances you can expect a decent return on investment on your event-going antics.

Today’s newsletter is going to be a bit more to the point than usual: I’m laid up at home with pneumonia (yes, I really am an 86-year-old grandmother.
Surprise!), so forgive the antibiotics-addled ramblings this week. I hope I’ll be back with non-pharmaceutically-enhanced ramblings next week.

Artificial intelligence: Y’all just can’t get enough

Our most-read stories consistently continue to be about AI. No big surprise, perhaps, the AI hype cycle continues apace. This week there’s been a bunch of
stories about the seedy underbelly of AI, including how humans are part of the problem, continuing to trick AI systems into generating boobs and 9/11 memes. Oh,
humans. We spoke with investors to figure out whether the future of AI has hope for us beyond daft memes. (Spoiler alert: Yes.)
</item 10>

<item 11>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
However, the challenge lies in deciphering which elements of the Mediterranean lifestyle contribute most significantly to improved health. Sotos-Prieto and her
team designed and developed a Mediterranean lifestyle index called MEDLIFE using a questionnaire that calculated an individual’s adherence to a Mediterranean
way of life. This index considers three primary components: food consumption, dietary habits, and physical activity, including rest, social habits, and
conviviality.

This type of analysis allowed the researchers to dissect the impact of each of these components, even drilling down to specific items like “hours of sleep” or
“socializing with friends”. Moreover, the MEDLIFE index could help capture synergistic effects of multiple components that may not be apparent when examining
individual components in isolation.

In their study, the team evaluated the impact of a Mediterranean-like lifestyle over the course of ten years in more than 110,000 participants located in the
UK.
</item 11>

<item 12>
When do the clocks change in 2023? (The Independent - Life and Style, 2023-10-24T05:50:17+00:00)
The Society has urged the UK government to adopt British Summer Time on a permanent basis.

“RoSPA is in favour of this proposal, and is calling for the government to adopt British Summer Time (GMT+1) all year,” the society states.

Dark, icy roads can be dangerous (Getty)

“This would mean road users will no longer experience the sudden onset of darkness during their autumn commutes, potentially saving many lives.”

And they’re not alone. The Royal Society for the Prevention of Accidents also supports the call to abolish DST, citing figures from the RAC Foundation which
state that road traffic collisions increase by 19 per cent in the fortnight after putting the clocks back one hour from British Summer Time, reducing by 11 per
cent when we put the clocks forward.

Increased immunity

Getting a good night’s sleep during the winter months is essential in protecting us against the seasonal increase in colds and flu. Research shows that even a
small reduction in sleep has been shown to impact your immune system, however.
</item 12>

<item 13>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
During prolonged periods of fasting, cells undergo a process called autophagy, which involves removing and recycling damaged cellular components, Antoun said.

CLICK HERE TO GET THE FOX NEWS APP

"This process is essential for maintaining proper cellular function and can help protect the brain from neurodegenerative diseases such as Alzheimer’s," he
explained.

More than six million Americans of all ages have Alzheimer's, and every 67 seconds, someone in America develops the disease, according to the Alzheimer’s
Association.
</item 13>

<item 14>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
“Whether he realises it or not, Mr Federline has not only violated the privacy and dignity of the mother of his children, he has undermined his own children,
whose privacy he should protect,” the statement read. “Putting aside his ITV interview, Mr Federline’s ill-advised decision to post an old video of his 11 and
12-year-old children was cruel, bottom of the barrel stuff. It was abhorrent.”

“In addition to demeaning himself and violating societal norms, he has now also created various legal issues for himself, including, but not limited to,
implicating cyber-harassment and cyber-bullying statutes, among other things.”

The Woman in Me hits shelves in the US and UK on 24 October.
</item 14>

<item 15>
Cannabis use in pregnancy linked to small birth size, other poor outcomes (Live Science: The Most Interesting Articles, 2023-12-13T17:21:53+00:00)
Using cannabis during pregnancy may come with a higher risk of poor outcomes, such as babies being born small for their gestational age, a new study suggests.

Among pregnant people who use cannabis, the risks are the highest for those who use the drug in both the first trimester and later in gestation, as opposed to
only the first trimester, according to the study, published Tuesday (Dec. 12) in the journal JAMA .

"What I think this study evaluates, that has not been evaluated previously, is whether the timing and amount of exposure matters, and what we saw was that
higher levels of cannabis exposure were associated with increased risks of adverse pregnancy outcomes," first study author Dr. Torri Metz , an associate
professor of obstetrics and gynecology at University of Utah Health, told Live Science in an email. Using cannabis in the first trimester still carries risk,
but the findings hint that stopping cannabis use within the first trimester could help prevent that risk from growing larger.
</item 15>

<item 16>
Cannabis use in pregnancy linked to small birth size, other poor outcomes (Live Science: The Most Interesting Articles, 2023-12-13T17:21:53+00:00)
In humans , cannabis exposure has been linked to slower-than-typical growth of the fetus, which can be related to problems with the placenta.

In the study, urine screening flagged 610 participants who had used cannabis in pregnancy. Nearly 200 used cannabis only in the first trimester, while the rest
tested positive for cannabis both in the first trimester and later in pregnancy.

Participants who used cannabis had a higher risk of experiencing at least one of the poor pregnancy outcomes — nearly 26%, compared with 17.5% in the group that
didn't use cannabis. The risk was highest for those who used cannabis late into pregnancy, and the risk also appeared to rise with the overall concentration of
THC byproduct in a person's urine.

The researchers initially considered the pregnancy outcomes as a group, rather than separately, because "we knew we did not have a large enough sample to
examine all of these outcomes independently," Metz told Live Science.
</item 16>

<item 17>
Sleepy tea, counting backwards and dense earplugs: Inside the lives of insomniacs (The Independent - Life and Style, 2023-10-01T08:55:56+00:00)
Long-time insomniac and video producer Preshita says she has tried many tricks over the years – “from drinking chamomile tea to counting backwards from 1,000”.
After much experimenting, she has found that taking a shower before bed and keeping her bedroom clutter-free were the most effective methods. “Someone
recommended masturbating, and that was another thing that worked,” she adds.

‘Still Up’ follows Lisa (Antonia Thomas) and Danny (Craig Roberts) as best friends who stay up late talking to each other because they can’t sleep (Courtesy of
Apple)

Millions of people struggle with insomnia in the UK alone. Studies have found that women are 40 per cent more likely to be affected by insomnia than men. “This
sex difference in insomnia emerges after puberty, suggesting that hormonal differences such as menstruation, pregnancy and menopause may be the cause of this
increased risk in women,” Dr Browning says.
</item 17>

<item 18>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
The study authors concluded that digital engagement – whatever the device – protects the brain. These findings reflect earlier studies that discovered that
older people who made active use of technology were less likely to get dementia.

Dr Eamon Laird, researcher in health and ageing at Limerick university, agrees that we should be encouraging older parents to try new things. And the further
out of their comfort zone they feel, the better. “It’s always good to keep the mind active and fresh,” he told me. “New challenges can help build and maintain
new brain connections and can be good for brain and overall health.”

If older people use technology to keep in touch with extended family and friends, that’s a double whammy. When my 84-year-old mother recently joined Instagram,
she not only expanded her grey matter but she also found an effective means of staying in touch with her grandchildren.
</item 18>

<item 19>
When do the clocks change in 2023? (The Independent - Life and Style, 2023-10-24T05:50:17+00:00)
Many academics, scientists and campaigners have called for the abolition of the clock turning-tradition, citing improvements to mental and physical health,
public safety and wellbeing.

But what are the advantages of such a decision? We speak to the experts to get the low-down on the issue.

Annual energy savings of £400

Professor Aoife Foley from Queen’s University Belfast has calculated that household consumers could save more than £400 per year from their electricity bill
depending on their tariff if the government scrapped DST at the end of October.

Dr Foley, who specialises in clean energy research, estimates that we could save £1.20 a day and dramatically reduce demand on the National Grid.

“By simply foregoing the winter DST in October, we save energy because it is brighter in the evening during winter, so we reduce commercial and residential
electrical demand as people leave work earlier, and go home earlier, meaning less lighting and heating is needed,” she said.
</item 19>

<item 20>
Sleepy tea, counting backwards and dense earplugs: Inside the lives of insomniacs (The Independent - Life and Style, 2023-10-01T08:55:56+00:00)
The symptoms of insomnia can last a long time; a longitudinal study conducted in the UK found that 69 per cent of respondents affected by the sleep disorder at
the start of the study still had insomnia 12 months later.

This may go to show how complex treating insomnia can be. Explaining the appeal of quick fixes, Dr Browning says, “In the short term you’re changing something,
so [they] can often [work] like a placebo. If hunger is keeping you awake, eating before bed will help. If your mattress is uncomfortable, sleeping on the floor
will help.” But the problem isn’t just that these methods don’t necessarily work – it’s that they could be used to exploit vulnerable insomniacs.

“I’m a sleep therapist, my doctorate is in insomnia and it’s very, very frustrating,” she says. “People who have insomnia are desperate.
</item 20>

<item 21>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
The scientists found that adoption of the Mediterranean lifestyle was indeed feasible and could be adapted to local contexts, such as availability of
ingredients, their affordability, local culinary traditions, and food preferences. Participants were found to have lowered their risk of cancer and
cardiovascular disease relative to the general population.

“We found that the three blocks of the MEDLIFE were independently associated with lower […] mortality,” explained Sotos-Prieto. “And within block 3 [physical
activity, rest, social habits, and conviviality] we found that participating in collective sports, limiting sedentary activities, and having adequate hours of
sleep (6-8 hours) were associated with lower mortality.”

However, there were some variables that could not be taken into account due to a lack of information. This was the case for olive oil consumption, a prominent
component of the Mediterranean diet previously associated with protective roles in many chronic diseases. “It is probable that we are underestimating the
Mediterranean lifestyle association,” said Sotos-Prieto.

To nap or not to nap?
</item 21>

<item 22>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
This type of chart illustrates situations in which low values of one variable (in this case, a short nap duration) lead to a decrease in the values of the
second variable (incidence of cardiovascular events), while the trend reverses at higher values.

“Short naps, which range from 0 to 30 minutes, were associated with lower incident cardiovascular disease,” said Sotos-Preito. “An inverse association between
short naps and mortality and cardiovascular diseases was found in our previous publications.”

When asked for a definitive answer as to whether napping was indeed beneficial or not, Sotos-Prieto indicated that more research is needed in this regard.

Adapting to the lifestyle

The challenge remains in how to put these results into practice in other countries with different, deep-rooted customs. Cultural adaptation of beneficial
practices is essential to make the Mediterranean diet and habits more appealing and practical for diverse populations in non-Mediterranean countries.
</item 22>

<item 23>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
Start by joining Dementia Research, a nationwide register that matches volunteers to research programmes.”

Even if your parents don’t require such intensive “parenting”, a simple supplement could help. A recent study from Columbia University involving 2,200 adults
aged 60 and over found that an inexpensive multivitamin formulated specifically for older people improved cognition, memory and focus. In fact, the results were
so marked that the researchers said the supplement could slow age-related memory decline by three years.

But while most of us can probably persuade our parents to take a multivitamin, suggesting they change their diet might be more complicated. Appetites fade as we
age, chewing becomes more difficult and those living alone don’t always feel inclined to cook. The important thing, say both Saunders and Laird, is that older
people consume plenty of protein.

“Older adults should be taking at least 1 to 1.5g of protein per kilogram of body weight,” says Laird.
</item 23>

<item 24>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
Based on these findings, Longo recommends that people talk to their neurologist about considering fasting-mimicking diets and other nutrition-based approaches
in support of standard-of-care drugs and therapies.

"Especially for Alzheimer’s disease, for which pharmacological interventions have had very limited efficacy, it will be very important to continue to study
fasting-mimicking diets and other dietary interventions that can make drugs more effective," he added.

Desplats, lead author of the UC San Diego study, told Fox News Digital that Longo’s studies are on a similar track, demonstrating the connection between
metabolism, fasting and brain health.

"The main difference is that we tested an approach that does not require calorie reduction, which may be more sustainable and safer for older people whose
metabolisms are already impacted by aging changes," she said.

COLORADO WOMAN WITH ALZHEIMER’S IS STILL VIBRANT AFTER MORE THAN 4 YEARS: ‘I REFUSE TO SURRENDER’

Dr.
</item 24>

<item 25>
When do the clocks change in 2023? (The Independent - Life and Style, 2023-10-24T05:50:17+00:00)
“There’s also a big drop in suicides and car crashes worldwide. That all adds up to tens of thousands of fewer deaths around the world from just one extra hour
of sleep.”

When did Daylight Saving Time begin?

The UK first introduced Daylight Saving Time in 1916 when the government introduced British Summer Time (BST) to encourage people to spend more time outdoors in
daylight.

The change hasn’t always proved popular, however, with the European parliament voting in favour of scrapping DST in 2019, a change that was due to take effect
for the first time in 2021, but plans have been stalled.

A 2019 YouGov poll found that the majority of Brits were marginally in favour of keeping DST, however, with 44 per cent electing to keep the current system,
while 39 per cent voted in favour of ditching the change.
</item 25>

<item 26>
We could end the AIDS epidemic in less than a decade. Here's how. (Live Science: The Most Interesting Articles, 2023-12-01T12:00:17+00:00)
Nearly 1 in 6 new HIV cases in 2022 were in girls and women ages 15 to 24, many of whom are in sub-Saharan Africa.

Once diagnosed and started on ART, women's viral suppression rates are "high and so are survival benefits," Abdool Karim said. Among all diagnosed women over
15, 82% had access to ART and 76% were virally suppressed in 2022. But starting ART first requires being tested for HIV, and testing rates remain low in
hard-hit regions, particularly among teens .

Many of the hardest-hit regions lack prevention programs for young women, and the few existing programs often miss girls who are not in school. Girls facing a
lack of education, poverty and food insecurity have an especially high risk of HIV, as do girls with older male partners. Intimate-partner violence and sexual
coercion often mean they cannot control when they are exposed to HIV.
</item 26>

<item 27>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
Mapeando la disparidad de calor

Estudios previos sobre el calor urbano han utilizado datos satelitales para estimar temperaturas de la superficie terrestre. En cambio, Chackraborty y sus
colegas evaluaron el estrés por calor utilizando el índice de calor del Servicio Nacional Meteorológico de los E.E. U.U. y el índice de humedad del Servicio
Nacional Meteorológico de Canadá (humidex), combinando la temperatura del aire y la humedad para describir mejor cómo se siente el calor. Utilizar modelos que
combinan estas variables fue una manera más certera de catalogar el estrés por calor de las ciudades estadounidenses entre 2014 y 2018.
</item 27>

<item 28>
Cannabis use in pregnancy linked to small birth size, other poor outcomes (Live Science: The Most Interesting Articles, 2023-12-13T17:21:53+00:00)
But as a secondary analysis, the researchers then zoomed in on specific pregnancy outcomes, to see which were most common in the available data.

In that analysis, cannabis use was linked to a higher chance that a baby would be born small, but it was not linked to a higher risk of high-blood-pressure
disorders in pregnancy.

Cannabis use was also tentatively linked to a risk of stillbirth, with the group that used cannabis showing a higher rate than those who didn't use the drug.
However, in a model that adjusted for other influential factors — such as nicotine exposure and the mother's age and insurance status — the cannabis-related
stillbirth result was no longer statistically significant.

"There are other studies that have also found an association between cannabis use and stillbirth , so it is concerning that we also saw this association in
unadjusted analyses," Metz said. However, because the link disappeared in the adjusted model, "this also means that we likely needed a bigger cohort to look
specifically at stillbirth as an outcome."
</item 28>

<item 29>
At 37, Alexandra found herself broke, heartbroken and living with her parents (The Age, 2023-11-25T18:00:00+00:00)
While it was wonderful to have the emotional and practical support, after three months I felt that If I didn’t get out there to live as an independent person, I
would quickly lose any sense of what I was capable of. But I’m incredibly grateful for the time I had living with my parents; I know it’s a huge privilege to
have them as a safety net. I ended up writing a memoir, Inconceivable, about my journey to become a solo mum – and the complexities of being a woman in your
late 30s who has to start over and move back in with your parents. I think while we’re all embracing this contemporary feminist movement where women can create
families of their own making, we’re also realising that we need help, that parenthood can’t happen alone.”
</item 29>

<item 30>
Daye now offers tampon-based STI screening — starting in the UK (TechCrunch, 2023-11-06T09:30:53+00:00)
We ensure that our patients are well-educated on the risks associated with HIV and are reminded of the need for regular testing. We’d like to play a meaningful
role in destigmatising sexual health and provide medically-backed advice on the recommended cadence of screening.”

The startup also gave us a breakdown of the main customers for its novel vaginal microbiome screening service a year+ on from that launch — saying there are
three main groups:
</item 30>

<item 31>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
One major limitation of the study is that it uses animal models that only represent certain aspects of disease and "do not present comorbidities or other
clinical diseases associated with aging, which are very common in Alzheimer’s patients," noted Desplats.

"Furthermore, the study was done under strictly controlled conditions that did not resemble the variety of people’s habits and environments," she added.

THE 8 BIGGEST ALZHEIMER’S DISEASE MYTHS — AND THE TRUTHS BEHIND THEM

The researchers hope that the public recognizes the importance of the circadian clock in regulating many aspects of health .

"Sustaining healthy sleep and eating habits that are more synchronized with the natural environment are vital in a society that is constantly exposed to food,
light and shift work," said Desplats.

Previous studies have supported this association between fasting and reduced Alzheimer’s risk.
</item 31>

<item 32>
Ultraprocessed foods with ‘feel-good chemicals’ could be as addictive as cigarettes and drugs, study suggests (FOX News - Health, 2023-10-19T09:30:48+00:00)
Additionally, Freirich recommended filling the majority of meals with minimally processed foods , as consuming more of these may result in eating fewer
ultra-processed foods.

CLICK HERE TO GET THE FOX NEWS APP

"Lastly, speak to a dietitian about how to get started on changing your diet for your personal health goals," she said.

Fox News Digital reached out to the University of Michigan researcher for additional comments.
</item 32>

<item 33>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
"The achieved weight loss using GLP-1 agonists, as well as the improved glucose control, seem to have significant benefits on cardiovascular outcomes, but
patients need to be informed about the relatively small incidence of abdominal side effects as seen in this cohort study," said von Schwarz.

"The benefits on cardiovascular risks , however, appear to outweigh the risks of side effects."

The U.S. Food and Drug Administration (FDA) lists "ileus" as a potential side effect of Ozempic.

Ileus is the inability of the intestine (bowel) to contract normally and move waste out of the body, according to Mayo Clinic.
</item 33>

<item 34>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
Because fasting-mimicking diets can be done in longer periods, they can help the body go into higher levels of ketosis, Antoun noted, "which is wonderful for
the brain."

CLICK HERE TO SIGN UP FOR OUR HEALTH NEWSLETTER

(Ketosis, which is when the body burns fat for energy instead of glucose, has been shown to have cognitive benefits.)

"Prolonged fasting can also help with leaky gut, which then can aid the brain," added Antoun.

In addition, intermittent fasting can help to control blood sugar , which can slow down the progression of Alzheimer's, the doctor said.

Over the past several decades, there has been a steady increase in diagnoses of Alzheimer's disease, Antoun noted.

"However, when we are able to detect neurodegenerative conditions early, we can take positive steps that may slow the process and mitigate any major side
effects of the disorder," he said.
</item 34>

<item 35>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
It’s been proven that what people eat can help prevent or slow Alzheimer’s disease — but what about when they eat?

Participating in intermittent (time-restricted) fasting could lead to a reduced risk of cognitive deterioration, a recent study published in the journal Cell
Metabolism suggests.

Researchers at University of California San Diego School of Medicine adjusted the feeding schedule of certain groups of mice so that they only ate within
six-hour windows each day.

ALZHEIMER’S BLOOD TEST COULD HIT THE MARKET IN EARLY 2024, RESEARCHERS SAY

(This would be equivalent to 14 hours of fasting for humans, the researchers noted.)

Compared to a control group of mice that ate on demand, the fasting mice showed improvements in memory, were less hyperactive in the evenings and had fewer
sleep disruptions .

They also were shown to have less buildup of amyloid proteins in the brain, which is a hallmark of Alzheimer’s disease.
</item 35>

<item 36>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
“Anyone with older parents should be urging them out for a walk five days a week – and when they have a companion, the walk also doubles as a social occasion,”
he explained. “If they can walk for longer than 20 minutes, even better. Our study showed that the risk of depression fell in proportion to the time spent
walking.”

As well as a daily walk, Laird recommends vitamin D and B12 supplements – both of which appear to moderate the chance of depression in older people. “Depression
matters,” he added. “Not just because it reduces quality of life, but because in older people there seems to be a link between depression and dementia which
we’re still unpacking.”

Health coach Susan Saunders found herself “parenting” her mother (who had dementia) while her own daughters were babies. “I’d advise anyone with a parent in the
early stages of dementia to investigate all the available research trials. Start by joining Dementia Research, a nationwide register that matches volunteers to
research programmes.”
</item 36>

<item 37>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
We suspect this Scent Stories Hamper will go down well with any recipient, with candles, hand wash, diffusers and more wrapped up in a hand-woven basket. The
scents of myrrh, fir tree and Nordic wood will have your lucky recipient breathing in the magic of Christmas through a swirl of seasonal aromas.

Enjoy the in-between days

(The White Company)

We all lose track of time over Christmas, not sure what day it is or questioning if it’s OK to eat mince pies and brandy butter for breakfast. But there’s still
plenty of time for fun and relaxation – a visit to see old friends, a quiet walk in the frosty woods and, of course, the fizz and sparkle of new year parties.

To help you get out of the house, even on the coldest mornings, this Down Filled Oversized Puffer Coat will keep you warm and help to make you look and feel
great, despite the excesses of Christmas.
</item 37>

<item 38>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
“I already read it and I’m very proud of her,” he told the outlet. “She put a lot of work into it, and it was very hard. I’m definitely excited, and I’m
extremely proud of her. It was a very tough one [to write].”

The Woman in Me is due for release on 24 October in the US and UK.
</item 38>

<item 39>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
“Dairy, fish or non-processed meat can help maintain muscle strength and function, reducing the risk of frailty as we age.”

In truth, anyone over 50 would do well to follow these simple guidelines: engage with something new every day, take a daily walk of at least 20 minutes,
socialise regularly, take a daily multivitamin for seniors and check the protein content of our meals. Perhaps we should think of it as self-parenting.
</item 39>

<item 40>
When do the clocks change in 2023? (The Independent - Life and Style, 2023-10-24T05:50:17+00:00)
Research shows that even a small reduction in sleep has been shown to impact your immune system, however.

Making the move from daylight saving time interferes with your natural circadian rhythm, the 24-hour biological cycle that is influenced by morning light and
evening darkness, however.

“It’s hard to understate the importance of a good night’s sleep,” says Giulia Guerrini, lead pharmacist of digital pharmacy Medino. “Having too much or too
little sleep can have adverse side effects, so you should aim to get between seven and eight hours of sleep as consistently as possible.”

Never underestimate the value of a good night’s sleep (Getty)

“One of the biggest disruptors to our sleep is when UK clocks go forward one hour at 1am on the last Sunday in March and go back one hour at 2am on the last
Sunday in October, which is rapidly approaching on 30 October.
</item 40>

<item 41>
Sleepy tea, counting backwards and dense earplugs: Inside the lives of insomniacs (The Independent - Life and Style, 2023-10-01T08:55:56+00:00)
“As much as CBTI is the gold standard across the world, there might be some people who need a bit of [medicinal] help as well, a bit like depression.”

In the meantime, Dr Browning says there’s no harm in trying the occasional Reddit recommendation – if it’s free. That might be an act of self-pleasure,
narrating the plot of Pride and Prejudice in your head, or listening to shipping forecasts. FaceTiming your best friend into the early hours of the morning –
like Lisa and Danny do in Still Up – probably isn’t encouraged, but it does make for a very good romcom.

‘Still Up’ is available for streaming on Apple TV+.
</item 41>

<item 42>
Sleepy tea, counting backwards and dense earplugs: Inside the lives of insomniacs (The Independent - Life and Style, 2023-10-01T08:55:56+00:00)
The series was inspired by creator Natalie Walter’s own experience with insomnia, and her late-night Facebook chats with Steve Burge, her co-writer on Still Up.
“As part of the research for [the show] we visited a sleep clinic, which was fascinating,” she tells me. “Some evolutionary biologists think the reason humans
have different sleep patterns is that during our early history, a few members of the tribe would always be awake and vigilant during the night, and so could
protect everyone else from predators. Not that I’d be much use fighting off a woolly mammoth.”

Just like depression or anxiety, insomnia can often be triggered by something. Whether it’s a life event as monumental as becoming a new parent, or something as
commonplace as jet lag, there are any number of things that can prompt a bout of sleeplessness. The issue, explains sleep therapist Dr Lindsay Browning, is that
insomnia can often remain long after the trigger has gone.
</item 42>

<item 43>
‘Is this worth it?’: The difficult questions the Shameless founders have had to ask each other (The Age, 2023-10-07T18:00:00+00:00)
Michelle Andrews (right) wears Venroy shirt, $280, and pants, $280. Credit: Hugh Stewart

Advertisement

Only five per cent of the letters submitted to the Ask Shameless inbox are published. But after reading hundreds of requests for advice in the past three years,
Andrews and McDonald are in touch with the most prevalent issues plaguing women today. One of those, says Andrews, is that “a lot of young women do not receive
the basic level of affection, attention or love from their male partners”. While there are questions the pair don’t feel qualified to answer yet – such as when
to have kids – there’s also a kind of magic in the fact that Shameless listeners have access to McDonald and Andrews while they’re still in the thick of these
struggles themselves. Loading Building a brand on trust is both a big achievement and a risk. How worried are they about getting it wrong? Turns out, not very.
</item 43>

<item 44>
Why the Apple Watch is being banned — and how Apple can avoid it (The Verge, 2023-12-19T18:16:57+00:00)
It’s not like how the watch uses its EKG capabilities to detect atrial fibrillation. On consumer wearables, SpO2 features generally have no medical use cases.
They’re essentially for “entertainment” purposes, and we’ve repeatedly reported that you should never, ever use them as any sort of replacement for traditional
pulse oximeters. The only real blow for Apple is if the rumors are correct and it’s working on sleep apnea detection. Losing the sensors in that instance would
make developing this feature harder. However, that feature would require a lengthy FDA clearance process. That means more advanced health features like sleep
apnea detection are more of a medium to long-term concern — and it’s very possible that Apple will have a workaround by the time such features are ready for
consumers.

That said, for this route to be successful, Iancu says it depends on the specific patent, ITC ruling, and what exactly Apple has planned as far as redesigning
the product.
</item 44>

<item 45>
Cannabis use in pregnancy linked to small birth size, other poor outcomes (Live Science: The Most Interesting Articles, 2023-12-13T17:21:53+00:00)
For the new research, each sample was screened for a specific molecule that appears in urine when the body breaks down tetrahydrocannabinol ( THC ), the
psychoactive compound in cannabis.

In addition, the researchers reviewed the participants' medical records to look at their pregnancy outcomes. They took note of preterm births, stillbirths and
instances when a newborn was born small for their gestational age; "small" was defined as being below the fifth percentile for their age and sex. They also
noted when the mother experienced pregnancy-related high-blood-pressure disorders, such as gestational hypertension or preeclampsia.

These outcomes have been tied to dysfunction of the placenta, the organ that supplies a growing fetus with nutrients and oxygen while removing waste from the
womb. Research in monkeys has suggested that cannabis exposure can alter gene activity in the placenta, and it's also linked to reduced oxygen and blood flow
through the organ.
</item 45>

<item 46>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
The researchers recommend that regulatory agencies and drugmakers consider updating the warning labels for their products, which currently don’t include the
risk of gastroparesis.

"This is critical information for patients to know so they can seek timely medical attention and avoid serious consequences," said Sodhi.

The decision about whether to take the drug in spite of these risks will depend on each patient’s individual situation, the researchers said.

"This decision should be individually assessed," said Etminan. "There are patients where the benefit of the drugs might outweigh the risks (very obese
individuals), whereas in other situations (healthy individuals who just want to lose a few pounds), the risks might outweigh the benefits."

"This is critical information for patients to know so they can seek timely medical attention and avoid serious consequences."

The study did have some limitations, the researchers noted.

"We did not have access to medical charts to ascertain all subjects' medical histories," said Etminan.
</item 46>

<item 47>
‘Zoom fatigue’ is common struggle for remote workers. Here’s how to handle it, according to experts (FOX News - Health, 2023-12-01T11:25:35+00:00)
"And this meant a lot of time looking at each other on-screen instead of in person."

Long after the pandemic, many of these habits have persisted.

"This video-ing of each other, it turns out, is far more tiring to humans than actually being together," said Nassar.

"One reason is that our brains are wired for actual in-person interactions, not wired for interactions on the screen."

Impacts of Zoom fatigue

While video calls can be convenient, Elliott warned that staring at a computer or phone screen for extended periods of time can result in negative mental health
consequences .

"Zoom fatigue can aggravate stress, anxiety and burnout among workers," he told Fox News Digital.

"Our brains are wired for actual in-person interactions, not wired for interactions on the screen."

"Some people share that spending so much time interacting on screens makes it difficult to interact in real life."

CAN YOU AVOID END-OF-THE-YEAR CAREER BURNOUT?
</item 47>

<item 48>
Meet Alliance DAO’s latest accelerator cohort of startups building in crypto winter (TechCrunch, 2023-10-18T18:00:33+00:00)
The platform aims to provide users with support for major blockchains and exchanges like OpenSea, Uniswap, Base, Polygon, Blur and Solana, to name a few. It’s
currently looking for strategic investors for its seed round.

Company name: Sleepagotchi

What it does: NFT-powered Sleep Game

Founders: Anton Kraminkin

Stage: Seed

The pitch: Sleepagotchi is a mobile app game that aims to help people develop healthy sleep habits through gamifying sleep with NFTs. The application is
currently available on Apple’s App Store. Its game rewards users daily for hitting sleep goals and also provides the ability to collect items in an effort to
motivate people to sleep better. The game has 14,000 monthly active users and a 41% one-year retention rate, its founder Anton Kraminkin said during demo day.
According to its website, 60.2% of users reported improved sleep since using its game.
</item 48>

<item 49>
Looking for a book to read? Here are 14 tips for October (The Sydney Morning Herald, 2023-10-01T21:04:20+00:00)
No doubt the updated edition will have the verdict on SBF. The Woman in Me

Britney Spears, Simon & Schuster, $49.99. October 25 The huge-selling American singer has negotiated the slings and arrows of outrageous fortune in her 41
years, but at the heart of this book – said to have earned her a $US15 million ($23.3 million) advance – is the controversial “conservatorship” by which her
father and others were given almost complete control of her life, but still failed to stop it going off the rails many times.

Sure to be a bestseller, the book is described as a candid account of her life – exactly what her fans want. Mr Einstein’s Secretary

Matthew Reilly, Macmillan, $44.99. October 17 Hannah Fischer lived her early life in Berlin, and her next door neighbour was Albert Einstein – he seems to be
having a popular culture moment. She idolised him, and she loved physics.
</item 49>

<item 50>
Sleepy tea, counting backwards and dense earplugs: Inside the lives of insomniacs (The Independent - Life and Style, 2023-10-01T08:55:56+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Lavender oil. Eating kiwis. Masturbation. Everyone has their own “hacks” when it comes to falling asleep in 2023; the days of counting sheep are long gone.
Jennifer Aniston’s top tip for battling insomnia is to “sleep with my phone at least five feet away from me”, while Martha Stewart recommends focusing on your
breathing.
</item 50>

<item 51>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
In a blog post ahead of today’s hearing — which deploys a crisis-PR-esque headline claim of “setting the record straight” — she criticized the article as “a
series of insinuations looking for a home”; claiming it paired an outline of “a selection of meetings I had, of events I attended, or conferences I addressed”
with “a conspiratorial tone” in an attempt “to create the impression of financial influence where there is none”.

Fotiadis was asked by the LIBE committee about the accusation that the journalists had, essentially, been spreading disinformation — and specifically whether he
believed Johansson and the Commission’s response to it amounted to a restriction on media freedom. He responded by saying he did not think that was the case.
But went on to express surprise at how the Commission had reacted to the scrutiny — to its instinct to deploy “spin-doctor” tactics to try to discredit the
article, rather than engaging with the substance of the concerns being raised.
</item 51>

<item 52>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
“Encontramos que la disparidad actual era bastante consistente entre las ciudades: en más del 90% de las ciudades que consideramos, encontramos desigualdades a
la exposición al calor relacionadas tanto en los ingresos como en la raza”, dijo TC Chakraborty, científico de la Tierra en el Laboratorio Nacional del Noroeste
Pacífico y autor principal del estudio. Este tipo de información puede ayudar a los líderes de ciudad a usar mejores medidas de las disparidades del calor, así
como proteger a las poblaciones en mayor riesgo de exposición al calor.
</item 52>

<item 53>
‘Is this worth it?’: The difficult questions the Shameless founders have had to ask each other (The Age, 2023-10-07T18:00:00+00:00)
Converse shoes, $130, from Hype DC. Credit: Hugh Stewart Says McDonald, “If I was to psychoanalyse us, I’d say we felt guilty for having that platform that
young.” But that imposter syndrome is nowhere to be seen in 4am, in which Andrews and McDonald are happy to take their rightful place as agony aunts to young
Australian women. In it, readers trust Andrews, McDonald and other Shameless columnists with their quandaries on everything from infidelity to sibling rivalry.
The book comes at a time when many young women have trust issues. TikTok is serving eating-disorder content to those already struggling, influencers and
celebrities post undisclosed advertisements, and algorithms work to push everything from egg-freezing to injectables. Everywhere young women look, someone is
making money off them. Zara McDonald (left) wears Venroy mini dress, $200. Michelle Andrews (right) wears Venroy shirt, $280, and pants, $280.
</item 53>

<item 54>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Prints and scans are good quality. It's also wireless and you can print from your phone too.

You've likely seen these candles floating around your feeds and they're great buys to treat yourself or to gift others. They're 13.5 ounces, smell good, and are
hand-poured in the US. Also astrology is fun, whether you're actually into it or not—according to the company, I, Nena, having been born on March 28, am
reclusive by nature. Accurate!

Photograph: Loop

I (Adrienne) have two pairs of these ear plugs, which are the Best for Sleep in our Best Earplugs guide. They are stylish, have different-sized ear tips, and
stay put much more easily than the foam ones that you buy in a giant can. I like that they're reusable!

This handy tool has been steadily $25 for the last few months. It isn't a huge discount, but if you have pets, you need this.
</item 54>

<item 55>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
“One way to start could be to emphasize the use of fresh, local products and ingredients in Mediterranean-style meals,” said Sotos-Prieto. “[But] changing
dietary habits and lifestyle is a gradual process, and affordability is also an important question.”

Other questions remain as to how governments should invest in introducing new healthy habits, which ones should be given preference, and how much change is it
enough to start seeing benefits.

The task is not simple since culture can define anything from ingredients and recipes to different social habits and work-life schedules. But Sotos-Prieto is
optimistic.

“I think that picking realistic goals, even if small, and sustaining them over time can make a difference [in public health],” concluded Sotos-Prieto.

Reference: Maroto-Rodriguez J. et al., Association of a Mediterranean Lifestyle With All-Cause and Cause-Specific Mortality: A Prospective Study from the UK
Biobank, Mayo Clinic proceedings (2023).
</item 55>

<item 56>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
The goal of the restricted eating is to restore the circadian rhythm, the researchers said, which could help counteract the numerous disruptions that
Alzheimer’s patients face when it comes to sleep and schedule-related confusion.

HIDDEN BELLY FAT COULD SIGNAL ALZHEIMER’S DISEASE RISK 15 YEARS BEFORE SYMPTOMS SHOW UP, STUDY FINDS

"Our study emphasizes the power of feeding timing in aligning the circadian clock and its impact on the brain," said senior study author Paula Desplats, PhD,
professor in the Department of Neurosciences at UC San Diego School of Medicine, in a statement to Fox News Digital.

"We were hopeful to see some improvements in pathology, but did not expect such profound effects in reducing plaques and inflammation and improving memory," she
went on.

"The effects of time-restricted feeding on lower amyloid pathology were also measurable in blood using markers found in the clinic, which was another important
finding."

The researchers hope that these findings will lead to human trials.
</item 56>

<item 57>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
“Este resultado fue muy interesante – que este nivel de desigualdad y segregación se correlacionara tan fuertemente con los niveles de disparidad de calor,”
dijo.

Proteger a los más vulnerables

“Estudios como este, que buscan comprender más a fondo las disparidades existentes en la exposición al calor, son importantes para identificar qué comunidades
corren mayor riesgo de sufrir cambios ambientales relacionados al cambio climático, como el calor extremo que cada vez empeora más”, dijo Tummala. Se necesitan
medidas de salud pública y estrategias de mitigación para proteger a los ciudadanos con mayor riesgo de sufrir calor – especialmente cuando el aumento de las
temperaturas se vuelve más común.
</item 57>

<item 58>
Daye now offers tampon-based STI screening — starting in the UK (TechCrunch, 2023-11-06T09:30:53+00:00)
For a further £29 they can also get a “comprehensive” consultation about their results with a nurse. Users who don’t purchase this optional extra, but do test
positive for an STI, will receive a free five minute call to walk them through their results and advise on next steps, per Daye.

One question we had is related to how sexual health clinics may routinely test for HIV when a patient attends — i.e. even if they’re at the clinic for another
sexual health worry. So if more people choose to adopt at-home testing for STIs, thanks to Daye’s convenient alternative, they may be missing out on the chance
to acquire important health info — since clinics or doctor’s offices can often nudge an attending patient to take the opportunity to test more widely while
they’re there in person.

Asked how it’s mitigating this risk, Daye told us: “We enable our patients to book in-clinic appointments for HIV screening, and in the future, we may also
expand to at-home blood testing for HIV.
</item 58>

<item 59>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
The shorter format is an opportunity to focus and update the information — there have been quite a few discoveries in lots of different aspects of deep sea
biology since I wrote "Ask an Ocean Explorer."

We know far more about the deep ocean and its inhabitants than about the moon or Mars, says Jon Copley. (Image credit: Giordano Cipriani via Getty Images)

SP: Research has made great strides in recent years, I'm sure. What are some of the most exciting, new discoveries you discuss in the book?

JC: We're finding out a lot more about how deep sea animals interact with each other and their environment. An area where we've seen a lot of interesting papers
over the past five years has been in sensory ecology — realizing how animals perceive their environment, how they respond to that, how they avoid being seen by
predators... It was nice to bring some of those together in a couple of the chapters.
</item 59>

<item 60>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
DOI: 10.1016/j.mayocp.2023.05.031

Feature image credit: Brooke Lark on Unsplash
</item 60>

<item 61>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
"Also, we could not look at risk with individual GLP-1 drugs, but this is probably a class effect of these drugs."

OZEMPIC-WEGOVY PILL MAY BE ON THE WAY: TRIAL SHOWS PROMISING RESULTS FOR NEW WEIGHT LOSS TABLET

The researchers also did not determine whether certain groups were at higher risk of this adverse side effect, but Etminan said he suspects that those with
preexisting GI conditions might be more susceptible.

California-based cardiologist Dr. Ernst von Schwarz, author of "The Secrets of Immortality," was not involved in the study but noted that it confirmed a higher
prevalence of pancreatitis, gastroparesis and bowel obstruction in patients on GLP-1 agonists.

"On the other hand, these drugs have been shown to reduce the risk of cardiovascular events as shown for Ozempic in 2016 in diabetics and in 2023 for Wegovy,"
he said in an interview with Fox News Digital.
</item 61>

<item 62>
Dangerous 'superbugs' are a growing threat, and antibiotics can't stop their rise. What can? (Live Science: The Most Interesting Articles,
2023-10-01T11:00:46+00:00)
Some lysins have entered mid- and late-stage human trials with hundreds of participants, in which they've been tested as supplementary treatments to antibiotics
but garnered mixed results.

Antibiotic stewardship can save lives, in the meantime

Until these next-gen bacteria slayers make it to market, immediate measures must be taken to stall the rise of superbugs, by preventing the misuse of
antibiotics that pressures bacteria to evolve resistance in the first place.

"By reducing individual risk, you anticipate that you will drop the overall population-level risk." Dr. Shruti Gohil, INSPIRE-ASP Trials

For example, doctors can be more diligent about confirming that bacteria, not viruses, are behind a patient's infection before prescribing antibiotics, said Dr.
Shruti Gohil , a lead investigator of four INSPIRE-ASP Trials , federally funded research aimed at improving hospitals' antibiotic use.
</item 62>

<item 63>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
Any reuse without express permission from the copyright owner is prohibited.
</item 63>

<item 64>
When do the clocks change in 2023? (The Independent - Life and Style, 2023-10-24T05:50:17+00:00)
Conversely, the switch from winter to summer time was found to have no effect.

People frequently report an increase in SAD and depressive symptoms in winter (Getty/iStock)

“This study shows that the transition from summer time to standard time was associated with an increase in the incidence rate of unipolar depressive episodes,”
the study authors concluded. “Distress associated with the sudden advancement of sunset, marking the coming of a long period of short days, may explain this
finding.”

A drop in heart attacks

Not everyone is convinced, however. Charlie Morley, author of Wake Up to Sleep, cites a 2014 study by the College of Cardiology, which reported a significant
drop in heart attacks in the 24 hours immediately following turning back the clocks.

“Fascinatingly, each year when the clocks go back for Daylight Saving and 1.6 billion people across 70 countries gain an extra hour in bed, there is a 21 per
cent decrease in heart attacks the next day,” he says.
</item 64>

<item 65>
Ultraprocessed foods with ‘feel-good chemicals’ could be as addictive as cigarettes and drugs, study suggests (FOX News - Health, 2023-10-19T09:30:48+00:00)
More research is still needed to fully understand the relationship between food and addiction, the experts all agreed.

CLICK HERE TO SIGN UP FOR OUR HEALTH NEWSLETTER

The University of Michigan study was a review and compilation of many other studies' data, Freirich pointed out.

"Ideally, to see if the type of food made a difference, you could run a controlled study with people consuming one meal plan with ultra-processed foods and
another with minimally processed foods and then measure their reactions — thoughts about food, rated enjoyment of food, cravings and dopamine levels," she said.

Those who are struggling with disordered eating , binge-eating or uncontrolled food cravings should work directly with a therapist or registered dietitian
experienced in eating disorders, Palinski-Wade recommended.

"They can help you to better understand your behaviors and emotions around food and improve your relationship with food so that cravings and addictive behaviors
can decrease," she said.
</item 65>

<item 66>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
El peligro del calor implacable

Las islas de calor urbano, zonas calientes de la ciudad donde el asfalto, alta densidad de edificios e infraestructura causan que la temperatura aumente más que
en las áreas circundantes, albergan millones de personas que no son capaces de escapar de los efectos del implacable calor del verano.

La exposición crónica al calor excesivo tiene un impacto en la salud cardiovascular, respiratoria y mental.

“Las personas que viven en zonas urbanas suelen caminar para hacer sus tareas diarias. Una de las ventajas de vivir en una ciudad es que las cosas están cerca y
puedes utilizar el transporte público, pero eso también significa que tienes que pasar más tiempo al aire libre”, dijo Neelima Tummala, médico y co-directora
del Instituto de Salud Ambiental en la Universidad George Washington, quien no estuvo involucrada en el estudio.
</item 66>

<item 67>
Author Melissa Lucashenko on playing with black and white binaries (The Age, 2023-10-06T04:50:00+00:00)
Save Log in , register or subscribe to save articles for later. Save articles for later Add articles to your saved list and come back to them any time. Got it
Normal text size Larger text size Very large text size This story is part of the Good Weekend October 7 edition. See all 15 stories . Melissa Lucashenko, the
only person ever to have won both the Miles Franklin Literary Award and TV’s Millionaire Hot Seat, is struggling to concentrate. We’re sitting on the back
terrace of the Avid Reader bookstore in Brisbane’s West End, drinking coffee in the late-winter warmth, which even in August is hinting at humidity. We’re
shaded by a fig tree, which bursts with bird life. To me, it feels lush and subtropical. Peaceful even. But Lucashenko is distracted by a particular bird that’s
dropping fig rubble all over us. “Sorry, that bloody bird is really annoying me, that’s a pest bird,” she says, breaking off our conversation.
</item 67>

<item 68>
Sleepy tea, counting backwards and dense earplugs: Inside the lives of insomniacs (The Independent - Life and Style, 2023-10-01T08:55:56+00:00)
Globally, it is estimated that around 10 per cent of adults meet the criteria for insomnia; the sleep disorder is characterised either by difficulty falling
asleep or staying asleep to such an extent that it disturbs your ability to function during the day.

Insomnia lies at the heart of the new Apple TV+ comedy series Still Up. The show follows Lisa (Antonia Thomas) and Danny (Craig Roberts), two best friends who
stay up late talking to each other because they can’t sleep. Lit by the blue glow emanating from their electronic devices, Lisa and Danny form a deep connection
over their nocturnal calls, with their friendship gradually drifting into something more. At one point, Lisa checks herself into a sleep clinic in London,
telling Danny she’s willing to “try anything” at this point – a sentiment the sleepless know all too well.
</item 68>

<item 69>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
Being social, says Laird, is as important as trying new things: “Research shows that those who are more social are also more resilient to chronic conditions and
often have a stronger immune system.”

Anyone with older parents should be urging them out for a walk five days a week Dr Eamon Laird, health and ageing researcher

Depression among the elderly is on the rise and often goes unnoticed. Gerontologists now believe that it is one of the most common psychiatric disorders among
the elderly – with half of all cases going undiagnosed. When elderly parents become depressed (many of them come from a generation not accustomed to talking
about their mental health), it can be difficult to know how to respond. But Laird’s latest report suggests that a daily walk could help. His study of more than
4,000 older adults found that as little as 20 minutes of daily walking could cut the risk of depression by up to 43%.
</item 69>

<item 70>
Fast fashion retailer ASOS struggles to engage consumers as company losses balloon (The Independent - Life and Style, 2023-11-01T15:36:20+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

We’ve all been there. A friend’s wedding is three days away and you don’t have anything to wear. The last thing you want to do is drag yourself around
high-street shops, so inevitably you turn to ASOS. After all, the company is known for its next day delivery and easy returns service.
</item 70>

<item 71>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
CLICK HERE TO SIGN UP FOR OUR HEALTH NEWSLETTER

In August, a Louisiana woman sued Novo Nordisk, the manufacturer of Ozempic and Wegovy, and Lilly, which makes another GLP-1 agonist, Mounjaro, claiming that
the companies "downplayed the severity of gastrointestinal events caused by Ozempic and Mounjaro — never, for example, warning of the risk of gastroparesis
(‘paralyzed stomach’) or gastroenteritis."

The woman, who used Ozempic for more than a year before switching to Mounjaro last month, alleged she was "severely injured as a result" of using both drugs,
the suit stated.

In a statement at the time, a spokesperson for Novo Nordisk told FOX Business that gastrointestinal events "are well-known side effects of the GLP-1 class" and
"are mild to moderate in severity and of short duration."
</item 71>

<item 72>
Emily Ratajkowski’s latest photo shoot sparks fury (The Independent - Life and Style, 2023-11-30T20:02:31+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Emily Ratajkowski’s latest photo shoot has sparked backlash among plus-size models and activists, who claim it promotes unhealthy narratives about body image.

The supermodel, 32, recently shared several images from her photo shoot with M Le Monde magazine. For the fashion editorial photographed by Oliver Hadlee
Pearch, Ratajkowski posed in a variety of looks featuring denim jeans and flowing tops. However, it was the second image that caught the attention of her
Instagram followers.
</item 72>

<item 73>
Ultraprocessed foods with ‘feel-good chemicals’ could be as addictive as cigarettes and drugs, study suggests (FOX News - Health, 2023-10-19T09:30:48+00:00)
Erin Palinski-Wade, a New Jersey-based dietitian with a focus on diabetes and nutrition, is skeptical that foods can be as addictive as drugs. (She was not
involved in the study.)

"Although foods rich in added sugar may stimulate the feel-good chemicals in the brain and become habit-forming, sugar itself is not addictive in the way
cocaine or another drug may be," she told Fox News Digital.

"Consuming sugar and then reducing or eliminating it from the diet will not result in withdrawal symptoms or side effects as would happen from a true
addiction," she continued.

"Food cravings are complex and tied into not just the nutrition profile of a food, but also the emotions and learned behaviors around eating."

APPLE A DAY — AND 4 OTHER GREAT FALL FOOD CHOICES THAT ARE HEALTHY, DELICIOUS AND FUN

Emotions, stress, overall metabolic health, sleep habits and learned feeding behaviors all shape people’s food choices, behaviors and responses, Palinski-Wade
said.
</item 73>

<item 74>
Cannabis use in pregnancy linked to small birth size, other poor outcomes (Live Science: The Most Interesting Articles, 2023-12-13T17:21:53+00:00)
Notably, the study reveals only a link between cannabis and certain poor pregnancy outcomes — it doesn't directly demonstrate that cannabis causes these
effects. But it does suggest that "cannabis use should be avoided during pregnancy to optimize maternal and neonatal [newborn] outcomes," the study authors
wrote in the report.

Related: Eating just 2 cannabis gummies can put small kids at risk of toxic effects

In the study, the researchers screened frozen urine samples that had been collected from 9,200 pregnant people at eight U.S. medical centers. The participants
were originally recruited between 2010 and 2013 for a long-term study on pregnancy outcomes and their samples have been stored since then.

The samples were taken during three time windows that respectively fell within the first trimester, the early second trimester, and the late second trimester
into the third.
</item 74>

<item 75>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
En vecindarios sin parques ni árboles grandes, donde el asfalto y los edificios absorben e irradian el calor del verano, a los residentes les puede resultar
difícil escapar de las temperaturas extremas tanto en interiores como en el exterior. Este tipo de exposición continua puede ser muy peligrosa. El cuerpo se
vuelve incapaz de enfriarse adecuadamente mediante la sudoración. La exposición crónica al calor excesivo tiene un impacto en la salud cardiovascular,
respiratoria y mental, dijo Tummala. “La exposición prolongada a temperaturas nocturnas elevadas puede afectar la calidad del sueño y la salud mental y
cardiaca,” dijo. “Estás constantemente a una temperatura elevada con la que tu cuerpo tiene que lidiar”.
</item 75>

<item 76>
Ultraprocessed foods with ‘feel-good chemicals’ could be as addictive as cigarettes and drugs, study suggests (FOX News - Health, 2023-10-19T09:30:48+00:00)
"A food craving or binge-eating is almost always tied to an emotional response," she said. "Chronic dieting, food shame, food accessibility and even early
childhood feeding experiences can all be tied back to food choices and disordered eating habits."

Although she believes that no single food is addictive, Palinski-Wade acknowledged that foods that are high in added sugar or added fats tend to be associated
with the strongest cravings and desire.

"These foods often trigger the release of feel-good chemicals such as dopamine in the brain, leading to cravings and potentially addictive-like eating
behaviors," she said.

"As you consume more and more of these foods, you build up a dopamine tolerance, meaning that you will have to eat even more of this food to experience the same
pleasure response," Palinksi-Wade said — which can contribute to the development of cravings and loss of control over eating behavior.

More research is still needed to fully understand the relationship between food and addiction, the experts all agreed.
</item 76>

<item 77>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Months later, after returning “kicking and screaming” to the “quote-unquote real world,” Kalmus was planning a return trip to the Possibility Alliance over the
winter holidays.

He was still mulling why the Possibility Alliance’s “low energy” lifestyle had felt so meaningful and what was missing from modern life.

Ethan Hughes his goats out to

“Everything is too fast,” Kalmus said. “It’s obvious to a lot of people, but it’s a new revelation to me. There’s nothing more important in life than
relationships.”

This article was originally published on NBCNews.com
</item 77>

<item 78>
After losing her leg to the flu, Virginia woman urges people to get vaccinated: ‘Don’t waste time’ (FOX News - Health, 2023-10-18T07:45:47+00:00)
She said, "You still might get it, but you may not end up in the ICU like I did … Considering the benefits that you could get and what the extreme, worst
outcome could be, it is an easy thing to do that is proven to make a tremendous difference for people," she added.

In addition to getting yearly vaccines, Miller takes steps to minimize her exposure and makes healthy lifestyle choices , such as eating nutritious foods and
exercising.

Dr. Gregg Sylvester, chief health officer at CSL Seqirus, a New Jersey biopharmaceutical company, noted that while Miller’s experience is not typical of most
women in her age range, "it probably occurs more often than we know."

The flu triggers inflammation of the respiratory tract, Sylvester said, which causes it to become irritated and can allow secondary or bacteria to enter.
</item 78>

<item 79>
When do the clocks change in 2023? (The Independent - Life and Style, 2023-10-24T05:50:17+00:00)
Live your life healthier and happier with our free Living Well newsletter, packed with wellness advice, practical tips and nutritious recipes Live your life
healthier and happier with our free weekly Living Well newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to
be emailed about offers, events and updates from The Independent. Read our privacy notice Thanks for signing up to the

Living Well email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Winter is coming, as the clocks go backwards one hour at 2am on Sunday 29 October.

This will give us an extra hour in bed as we prepare for the colder months when the sun sets earlier and days get significantly shorter.

The clocks won’t go forward again until Sunday 31 March 2024.

Even so, the debate as to whether we should continue to comply with Daylight Saving Time (DST) protocols continues to run rife.
</item 79>

<item 80>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
There are medications that can be used to help with the condition, he added.

Although these complications were rare, the researchers found them concerning, given that millions of people are using these medications worldwide.

The number of people in the U.S. using GLP-1 agonists for either diabetes or obesity reached 40 million in 2022, they noted.

"These drugs are becoming increasingly accessible, and it is concerning that, in some cases, people can simply go online and order these kinds of medications
when they may not have a full understanding of what could potentially happen," said first author Mohit Sodhi, a graduate of UBC’s experimental medicine program,
in the release.

The number of people in the U.S. using GLP-1 agonists for either diabetes or obesity reportedly reached 40 million in 2022.

"Given the wide use of these drugs, these adverse events, although rare, must be considered by patients thinking about using them for weight loss."
</item 80>

<item 81>
Sleepy tea, counting backwards and dense earplugs: Inside the lives of insomniacs (The Independent - Life and Style, 2023-10-01T08:55:56+00:00)
In her 1973 feminist novel Fear of Flying, author Erica Jong notes that, sometimes, the only way to overcome sleeplessness is by pretending you don’t care about
nodding off. “Then sleep became piqued, like a rejected lover, and crept up to try to seduce you.”

In a world where human sleep patterns have increasingly been plunged into chaos, people are having to turn to ever more creative – and often bizarre – means of
getting their 40 winks in. Today, the internet is littered with tips and tricks that promise a sound sleep, but not all of them are effective and none are
foolproof. (Kiwis, by the way, contain serotonin and antioxidants, which is why it’s thought they might have sleep-promoting benefits.) The result is a society
with a growing problem on its hands: persistent sleeplessness – otherwise known as insomnia.
</item 81>

<item 82>
Ultraprocessed foods with ‘feel-good chemicals’ could be as addictive as cigarettes and drugs, study suggests (FOX News - Health, 2023-10-19T09:30:48+00:00)
Could a craving for salty chips actually be a sign of addiction?

A new study from the University of Michigan suggests that could be the case.

Researchers reviewed 281 studies from 36 different countries, finding that 14% of adults and 12% of children showed signs of addiction to ultra - processed
foods , according to the Yale Food Addiction Scale (YFAS).

ULTRA-PROCESSED FOOD CONSUMPTION LINKED TO HIGHER RISK OF DEATH FROM OVARIAN, BREAST CANCERS: NEW STUDY

That’s close to the addiction levels seen for alcohol and tobacco, noted the study article, which was published in the journal BMJ.

Ultra-processed foods are those that are high in carbohydrates and fats, such as candy, ice cream and potato chips.

The study suggests that some people’s consumption of these foods may meet the criteria for substance use disorder , resulting in the "biopsychological
mechanisms of addiction and clinically significant problems."
</item 82>

<item 83>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
"Novo Nordisk stands behind the safety and efficacy of all of our GLP-1RA medicines when used consistent with the product labeling and approved indications."

CLICK HERE TO GET THE FOX NEWS APP

Novo Nordisk continued, "With respect to the study, as the authors acknowledge, the study has limitations, including potential confounding by indication and by
other factors."

The company added, "It is also important to note that the study analyzed data collected during the period between 2006 and 2020. During this time, Wegovy was
not on the market; Saxenda was first approved in December 2014. In addition, Victoza was FDA-approved in January 2010 and Ozempic was FDA-approved in December
2017."

Daniella Genovese of Fox News Digital contributed to this report.
</item 83>

<item 84>
‘Zoom fatigue’ is common struggle for remote workers. Here’s how to handle it, according to experts (FOX News - Health, 2023-12-01T11:25:35+00:00)
Attending meetings in pajama bottoms might seem like a job perk, but some remote workers have found that videoconferencing for work isn’t all it’s cracked up to
be.

In the years since the COVID pandemic triggered a spike in telecommuting, many have complained of so-called "Zoom fatigue."

Thought to be coined by Stanford University professor Jeremy Bailenson, the term refers to a level of exhaustion that comes with interacting with others on
camera all throughout the day.

REMOTE WORKERS RESIST MONDAY OFFICE HOURS, BUT BUILDING 'ORGANIZATIONAL CULTURE' IS KEY, SAYS EXECUTIVE

Dr. Kyle Elliott, a tech career coach in San Francisco, defines Zoom fatigue as "incessant tiredness or lack of energy as a result of spending a large quantity
of time on Zoom."

Additional symptoms can include physical tension (including headaches, eye strain and stiffness), moodiness, a sense of disengagement or difficulty
concentrating, according to Dr.
</item 84>

<item 85>
Sleepy tea, counting backwards and dense earplugs: Inside the lives of insomniacs (The Independent - Life and Style, 2023-10-01T08:55:56+00:00)
“People who have insomnia are desperate. I treat patients who are suicidal, who have quit their jobs, whose lives are completely on hold because of their
sleeping issues. And they’re vulnerable. My clients have spent hundreds and hundreds of pounds on things that made no difference. If people are being mis-sold
expensive things and they’re being preyed upon, that’s a huge problem.”

Rosie Davies-Smith, a PR consultant, says she has spent more than £600 on a variety of treatments, including a combination of doctor-prescribed and
over-the-counter medications, teas, supplements, weighted blankets, and eye masks. “While supplements, exercise, and sleep hygiene provided some relief, the
true breakthrough came from addressing the root causes of my insomnia through therapy,” she tells me.
</item 85>

<item 86>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
“Meals are something that happens around family and friends,” she continued. “The conviviality and social aspect are also characteristic. Physical activity is
important in the context of community life, and adequate rest including the typical short mid nap or siesta.”

Sotos-Prieto and researchers from the Universidad Autónoma de Madrid in Spain and the Harvard Chan School of Public Health in the USA are exploring the
feasibility and impact of adopting the Mediterranean diet and lifestyle among non-Mediterranean populations using locally available products and within their
own cultural contexts.

“We are seeing the transferability of the lifestyle [outside the Mediterranean] and its positive effects on health,” she added. The most significant perk? A 29%
lower risk of mortality in both men and women.

Breaking down the effects

Scientists stress that the Mediterranean diet should be understood more as a way of life than a mere dietary pattern with scientific evidence acquired over the
last four decades establishing its benefits on life expectancy, quality of life, and the prevention of several chronic diseases.
</item 86>

<item 87>
Why the Apple Watch is being banned — and how Apple can avoid it (The Verge, 2023-12-19T18:16:57+00:00)
And there are indications that Apple is actively pursuing that option. Bloomberg reports that Apple engineers are scrambling to alter the blood oxygen
algorithms on the watches. The report quotes an unnamed Apple spokesperson saying the company plans to submit a workaround to the US customs agency to get the
product back on shelves.

Do Apple’s SpO2 sensors even matter? Speaking as a wearables reviewer, removing the SpO2 sensors wouldn’t be the end of the world for Apple in the short term.
Apple’s blood oxygen features are mostly for wellness and sleep tracking — and they’re not that useful beyond determining your nightly baseline. I’m willing to
bet the average Apple Watch user forgets that the blood oxygen features even exist. In the case of the Apple Watch, it periodically takes SpO2 readings in the
background, or you can actively take a spot check. However, Apple itself doesn’t really make wide use of these metrics. It’s not like how the watch uses its EKG
capabilities to detect atrial fibrillation.
</item 87>

<item 88>
Sleepy tea, counting backwards and dense earplugs: Inside the lives of insomniacs (The Independent - Life and Style, 2023-10-01T08:55:56+00:00)
Rosie Davies-Smith, a PR consultant, says she has spent more than £600 on a variety of treatments, including a combination of doctor-prescribed and
over-the-counter medications (Getty Images)

As with many other mental health disorders, therapy can often provide long-term relief from insomnia. The most effective of these therapies is Cognitive
Behavioural Therapy for Insomnia (CBTI),” says Dr Browning, describing it as a “complete cure” that a lot of people don’t know about. “Different from CBT for
depression or CBT for anxiety, CBTI works by addressing the negative thoughts and worries that perpetuate insomnia.”

Other avenues of treatment are also proving increasingly fruitful. A new drug called Quviviq was just approved by the NHS last week. Dr Browning is optimistic
about the “exciting” new medication, explaining that it acts in a very different way to other sleeping pills, which “knock you out” but cause people to develop
a tolerance.
</item 88>

<item 89>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
This is an authorized translation of an Eos article. Esta es una traducción al español autorizada de un artículo de Eos.

Cuando cada verano temperaturas récord y domos de calor envuelven amplias zonas de los Estados Unidos, las personas experimentan estos eventos de calor extremo
de manera diferente. Aquellos que viven en vecindarios históricamente marginalizados, donde el uso de la tierra y las políticas de vivienda discriminatorias
hicieron que la segregación y el racismo florecieran, al día de hoy aún presentan mayor riesgo por las temperaturas altas y los efectos del estrés por calor en
la salud.

En un nuevo estudio publicado por One Earth, investigadores demostraron que en 481 ciudades estadounidenses el estrés por calor afecta a las personas pobres y
de color desproporcionalmente.
</item 89>

<item 90>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
The researchers could not assess whether the condition was temporary or permanent.

Compared to another weight loss drug , bupropion-naltrexone, those who took a GLP-1 agonist were 3.67 times more likely to develop stomach paralysis, had a 9.09
times higher risk of pancreatitis and were 4.22 times more likely to have bowel obstruction.

OZEMPIC, WEGOVY AND ALL THOSE CRAZY, VIVID DREAMS: IS THERE A CONNECTION?

For the cases of stomach paralysis, the researchers could not assess whether the condition was temporary or permanent.

"There are reports from other journalists where they have met patients whose symptoms have not gone away despite stopping the drugs," study co-author Dr. Mahyar
Etminan, associate professor in the Departments of Ophthalmology & Visual Sciences and Medicine at UBC, told Fox News Digital.

There are medications that can be used to help with the condition, he added.
</item 90>

<item 91>
When do the clocks change in 2023? (The Independent - Life and Style, 2023-10-24T05:50:17+00:00)
“One of the most important aspects of a healthy sleep schedule is waking up around the same time each morning, so try to limit yourself to a one-hour window if
you need to adjust when you get up in the morning and when you go to sleep at night. One hour sounds like an insignificant amount of time, but it can completely
throw our circadian rhythm, or more simply known as internal clock, off balance,” he says.

Despite this, a spokesperson for Sleep School, a science-based sleep education and therapy service, told The Independent that it is “impartial” on the extent to
which the clocks changing impacts sleep, arguing that the important factor is the duration of time asleep and a consistent schedule.

Fewer depressive episodes

A Danish study from 2017 of more than 185,000 people over 15 years found that the transition from summer time to standard time was associated with an 11 per
cent rise in depressive episodes. Conversely, the switch from winter to summer time was found to have no effect.
</item 91>

<item 92>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
La correlación de los índices de calor mapeados con los datos del censo reveló que los vecindarios de bajos ingresos y los residentes de color experimentaron
temperaturas más altas y mayor humedad, lo que en conjunto amplifica el estrés por calor. Las zonas censales con mayores ingresos sufrieron menos estrés por
calor. El estrés por calor también fue generalmente mayor en las zonas con un mayor porcentaje de residentes negros y afroamericanos.

Áreas censales de Baltimore coloreadas según el índice de calor y el porcentaje de residentes negros. Una comparación indica que donde una mayor proporción de
residentes son negros, el estrés por calor es mayor.
</item 92>

<item 93>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
OZEMPIC DIABETES AND WEIGHT LOSS MEDICATION UNDER INVESTIGATION AFTER A FEW REPORTS OF SUICIDAL THOUGHTS

Stomach paralysis, officially known as gastroparesis, prevents the nerves and muscles in the stomach from moving food into the small intestine, which keeps
digestion from occurring, as described on Cleveland Clinic’s website.

In addition to stomach paralysis, the drugs were linked to a greater risk of pancreatitis (inflammation of the pancreas) and bowel obstruction, which prevents
food from passing through the small or large intestine, the release stated.

UBC researchers examined the health insurance claim records for approximately 16 million U.S. patients who were prescribed Ozempic, Wegovy or either semaglutide
or liraglutide medications across a 14-year span (between 2006 and 2020).

The researchers could not assess whether the condition was temporary or permanent.
</item 93>

<item 94>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
Scientists unravel the factors of the Mediterranean lifestyle that lead to reduced mortality and how it can be adopted in non-Mediterranean populations.

Picture this: Olive oil, tomato, garlic, and an abundance of fruits — a delightful communal meal followed by a short nap. Throw in some sun and moderate warm
temperatures and you might find yourself transported to the idyllic Mediterranean.

But what if I told you that you bring the benefits of the Mediterranean lifestyle home with you, even if you live far from the region? Just like a cherished
souvenir brought back from holidays.

“The Mediterranean lifestyle represents a traditional way of living based on a plant-based diet rich in fruits, vegetables, legumes, nuts, whole grains, and
healthy oils (e.g., olive oil), moderated intake of fish, dairy and very low in red and processed meats or sweets along with food habits such as adding spices
instead of salt,” explained Mercedes Sotos-Prieto, assistant professor at the Department of Preventive Medicine, Public Health and Microbiology at the
Universidad Autónoma de Madrid.
</item 94>

<item 95>
Emily Ratajkowski’s latest photo shoot sparks fury (The Independent - Life and Style, 2023-11-30T20:02:31+00:00)
“Every woman I know - doesn’t matter what they look like, or if they’ve commodified their image or not - knows what it feels like to be looked at, to be
rejected, to get attention for how they look,” she told The Independent in 2021.

Back in 2019, Ratajkowski defended her friend against body-shaming trolls after their bodies were compared on Instagram. The model shared a bikini-clad post to
promote her swimwear line, Inamorata, but several users accused Ratajkowski of sharing the photograph to make her body look “better”.

In response, Ratajkowski commented: “I love my friend’s body and both her and I think she looks great here! And I’m proud she’s rocking my suits. All these
haters are crazy. Just because you’re used to seeing one body type on the internet doesn’t mean that that’s the only kind that should be considered
‘beautiful’.”
</item 95>

<item 96>
Emily Ratajkowski’s latest photo shoot sparks fury (The Independent - Life and Style, 2023-11-30T20:02:31+00:00)
While the body positivity movement has made waves over the past 10 years, this year in fashion was especially devoid of inclusivity or plus size models.
According to Vogue’s Business Size Inclusivity Report, only 0.6 per cent of looks shown throughout the autumn/winter 2023 fashion season were modelled by
plus-size people.

Despite the fact that the plus-size clothing market is expected to reach $288bn this year, according to Future Market Insights, advocates have maintained that
they’re unable to purchase clothing that’s both sustainable and inclusive. “I have to wear fast fashion and high street to major red carpet moments, and that’s
great, but I want the option to wear high end items of my choosing and it’s not available,” Holliday told Elle UK in 2019. “But it’s either that or I run around
naked. Plus-size fashion is not there yet.”

The Independent has contacted representatives for Ratajkowski and M Le Monde for comment.
</item 96>

<item 97>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
To nap or not to nap?

The siesta, a brief afternoon nap, is a traditional habit in Mediterranean countries. But scientists are undecided as to whether it is a healthy practice.

In the current study, specific napping habits were found to be associated with higher risk of mortality and cardiovascular disease. However, and similar to the
case of olive oil consumption, the researchers say they did not have detailed information on frequency and duration of naps or sleep structure, such as how
often and for how long, which they say weakens their conclusion.

“Moreover, reverse causation is also possible, with people napping because of subclinical conditions or other chronic diseases (for instance, if they had more
prevalence of sleep apnea), especially since napping faces a stigma in Anglo-Saxon countries,” said Sotos-Preito.

”Previous studies have found a J-shaped relationship — a smile-like curve — between napping and cardiovascular diseases,” said Sotos-Prieto.
</item 97>

<item 98>
Ultraprocessed foods with ‘feel-good chemicals’ could be as addictive as cigarettes and drugs, study suggests (FOX News - Health, 2023-10-19T09:30:48+00:00)
Part of the reason that ultra-processed foods have addictive properties is that they deliver fats and carbs to the gut much faster than minimally processed
foods, the researchers wrote.

These foods also contain flavor and texture additives that could make them more addictive.

DEPRESSION RISK SPIKES FOR THOSE WHO EAT THESE UNHEALTHY FOODS, STUDY FINDS: ‘NOT A COINCIDENCE’

"There is converging and consistent support for the validity and clinical relevance of ultra-processed food addiction," said lead researcher Ashley Gearhardt, a
professor of psychology at the University of Michigan, in a press release announcing the study.

"By acknowledging that certain types of processed foods have the properties of addictive substances, we may be able to help improve global health."

Tanya Freirich, a registered dietitian nutritionist in Charlotte, North Carolina , who was not involved in the study, called out several warning signs of
addictive behaviors surrounding food.
</item 98>

<item 99>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
Previous studies have supported this association between fasting and reduced Alzheimer’s risk.

Last year, a study led by the USC Leonard Davis School of Gerontology in Los Angeles also found that mice that followed a fasting diet showed lower levels of
"plaques and tangles" in the brain, reduced brain inflammation and better performance on cognitive tests.

"Cycles of a fasting-mimicking diet (FMD) had strong effects against Alzheimer’s symptoms in two different types of Alzheimer’s mouse models," the lead author
of that study, USC biogerontologist Dr. Valter Longo, told Fox News Digital.

"Fasting decreases pro-aging factors that are secreted after we eat, which can slow down the aging of the brain."

"In mice, the effects of FMD cycles were very strong and wide, meaning they affected both learning and memory and also Alzheimer’s pathology peptides/proteins
(amyloid and tau)."
</item 99>

<item 100>
Graph query row:
article: When do the clocks change in 2023?
published_on: 2023-10-24T05:50:17+00:00
publication: The Independent
connected_entities: [{'entity': 'The Independent', 'entity_type': ['__KGBuilder__', '__Entity__', 'Publisher'], 'relationship': 'PUBLISHED_BY'}, {'entity':
'circadian rhythm', 'entity_type': ['__KGBuilder__', '__Entity__', 'Topic'], 'relationship': 'MENTIONS'}, {'entity': 'public safety', 'entity_type':
['__KGBuilder__', '__Entity__', 'Topic'], 'relationship': 'MENTIONS'}, {'entity': 'carbon emissions', 'entity_type': ['__KGBuilder__', '__Entity__', 'Topic'],
'relationship': 'MENTIONS'}, {'entity': 'Living Well newsletter', 'entity_type': ['__KGBuilder__', '__Entity__', 'Product'], 'relationship': 'MENTIONS'},
{'entity': 'Daylight Saving Time (DST)', 'entity_type': ['__KGBuilder__', '__Entity__', 'Topic'], 'relationship': 'MENTIONS'}, {'entity': 'Clocks go backwards
one hour', 'entity_type': ['__KGBuilder__', '__Entity__', 'Event'], 'relationship': 'MENTIONS'}, {'entity': 'Clocks go forward', 'entity_type':
['__KGBuilder__', '__Entity__', 'Event'], 'relationship': 'MENTIONS'}, {'entity': 'Aoife Foley', 'entity_type': ['__KGBuilder__', '__Entity__', 'Person'],
'relationship': 'MENTIONS'}, {'entity': 'Queen’s University Belfast', 'entity_type': ['__KGBuilder__', '__Entity__', 'Organization'], 'relationship':
'MENTIONS'}, {'entity': 'clean energy research', 'entity_type': ['__KGBuilder__', '__Entity__', 'Topic'], 'relationship': 'MENTIONS'}, {'entity': 'energy
savings', 'entity_type': ['__KGBuilder__', '__Entity__', 'Topic'], 'relationship': 'MENTIONS'}, {'entity': 'mental and physical health', 'entity_type':
['__KGBuilder__', '__Entity__', 'Topic'], 'relationship': 'MENTIONS'}, {'entity': 'wellbeing', 'entity_type': ['__KGBuilder__', '__Entity__', 'Topic'],
'relationship': 'MENTIONS'}, {'entity': 'electricity demand', 'entity_type': ['__KGBuilder__', '__Entity__', 'Topic'], 'relationship': 'MENTIONS'}, {'entity':
'clock turning-tradition', 'entity_type': ['__KGBuilder__', '__Entity__', 'Topic'], 'relationship': 'MENTIONS'}, {'entity': 'National Grid', 'entity_type':
['__KGBuilder__', '__Entity__', 'Organization'], 'relationship': 'MENTIONS'}, {'entity': 'Professor Foley', 'entity_type': ['__KGBuilder__', '__Entity__',
'Person'], 'relationship': 'MENTIONS'}, {'entity': 'Royal Society for the Prevention of Accidents', 'entity_type': ['__KGBuilder__', '__Entity__',
'Organization'], 'relationship': 'MENTIONS'}, {'entity': 'daylight saving time', 'entity_type': ['__KGBuilder__', '__Entity__', 'Topic'], 'relationship':
'MENTIONS'}, '(+50 more)']
</item 100>
=== END ITEM id=56b03109625c6e47 ===
