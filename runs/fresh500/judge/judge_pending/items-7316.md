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

=== ITEM id=f9d61621ee2b477f ===
Gold sentences and facts:
Sentence 0: Leqembi (lecanemab), developed by Eisai in collaboration with Biogen, was the first and only approved drug for Alzheimer’s in July 2023.
  Fact 0.0: Leqembi (lecanemab) was developed by Eisai.
  Fact 0.1: Leqembi (lecanemab) was developed by Eisai in collaboration with Biogen.
  Fact 0.2: Leqembi was the first approved drug for Alzheimer's in July 2023.
  Fact 0.3: Leqembi was the only approved drug for Alzheimer's in July 2023.
Sentence 1: Such developments will take years to realise, scientists caution, and a great deal needs to be done in the short term to deal with dementia.
  Fact 1.0: Such developments will take years to realise, according to scientists.
  Fact 1.1: Scientists caution that a great deal needs to be done in the short term to deal with dementia.

Retrieved items:
<item 1>
New Alzheimer’s drugs bring hope of slowing disease for UK patients (The Guardian, 2023-12-17T10:00:23+00:00)
In the long term, scientists also point to a number of recent developments which have raised hopes that it may be possible to tackle dementia more directly and
effectively. One major challenge they have faced is the problem of getting drugs to pass through the blood-brain barrier, which controls the movement of ions
and molecules from our bodies to our brains. That makes it difficult to get drugs into the central nervous system to tackle problems such as amyloid plaques.

“However, researchers are developing active transport methods for getting drugs across the blood-brain barrier,” said Mummery. “For example, we are now
exploring ways of helping drugs get into the brain much more efficiently, and that could have a major impact.”

Such developments will take years to realise, scientists caution, and a great deal needs to be done in the short term to deal with dementia.

“It is clear we have taken a step in the right direction but there is much more to do before we can have successfully dealt with these processes that are
happening to our brains,” said Thomas.
</item 1>

<item 2>
Dangerous 'superbugs' are a growing threat, and antibiotics can't stop their rise. What can? (Live Science: The Most Interesting Articles,
2023-10-01T11:00:46+00:00)
And, scientists need to make sure PNA-based treatments don't inadvertently mess with human cells or helpful bacteria.

Related: 'Death screams' of swarming bacteria help their comrades survive antibiotic attacks

In addition to peptides like PNAs, enzymes called lysins are another promising treatment option. Lysins are used in nature by phages to split bacteria open from
the inside. They act like tiny swords that slice through the outer wall of a bacterial cell, spilling its guts. The molecular sabers are unlikely to promote
resistance because bacteria cannot easily change the essential cell-wall components that lysins target.

Lysins slaughter bacteria quickly upon contact, and they can be very specific, killing some types of bacteria while sparing others. Furthermore, lysins can be
tweaked in the lab to change which bacteria they target, boost their potency and improve their durability in the body.
</item 2>

<item 3>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
This comes after several failed attempts, and one controversial false start in the recent years.

Alzheimer’s disease is characterised by amyloid beta deposits on brain cells leading to shrinking and loss of cognitive abilities. Despite a clear marker of
amyloid plaques and a target area to work on, pharma companies failed to address plaque removal or a statistical improvement in cognitive functioning after
plaque removal, till the recent approval. Pfizer, Eli lilly, Merck and many others faced failure in the space. The amyloid theory itself was in question.

Biogen’s adacanumab had a peculiar start. The company itself stopped development in 2019, but it surprisingly pursued a high-dose study into 2021. Later, FDA
approved adacanumab with an accelerated approval for high-dose version, which faced sharp criticism. Three advisers resigned over the approval of the drug that
could have cost $56,000 per annum to administer.
</item 3>

<item 4>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
Didn’t take your meds? The Keep knows and can trigger a smartphone notification on your or a companion’s phone.

To the founders, Keep is more than just a secure box; it’s a solution to harm reduction and medication management.

I recently spoke with co-founder, president and chairman Philip Wilkins about the company’s journey from a preorder success story to finding an enterprise
offering by partnering with Canadian healthcare providers.

From cannabis to medicine

Wilkins is an earnest entrepreneur. Spend a few minutes with him, and it’s clear he’s passionate about solving the problem of safeguarding medicine.

This was the second time I spoke with him. The first was back In 2019 when his company won an innovation award at CES 2020. This award was later rescinded
because the device was marketed as a cannabis storage device. In 2019, going into 2020, the trade group hosting CES had a strict but convoluted stance on
cannabis products. Somehow, Keep Labs won an award.
</item 4>

<item 5>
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
</item 5>

<item 6>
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
Dangerous 'superbugs' are a growing threat, and antibiotics can't stop their rise. What can? (Live Science: The Most Interesting Articles,
2023-10-01T11:00:46+00:00)
Other safeguards can include auditing doctors' prescriptions to see if narrower-spectrum drugs could be used instead of broad ones, or requiring special
clearance for the broadest-spectrum drugs. These steps are essential not only in hospitals but everywhere antibiotics are prescribed, from primary care to
dentistry, Gohil said.

Each interaction between a doctor and their patient matters.

Gohil stressed that "by reducing individual risk, you anticipate that you will drop the overall population-level risk," and eventually slash the prevalence of
multidrug-resistant bugs.
</item 8>

<item 9>
New Alzheimer’s drugs bring hope of slowing disease for UK patients (The Guardian, 2023-12-17T10:00:23+00:00)
“It is a challenge, and a very important one.”
</item 9>

<item 10>
New Alzheimer’s drugs bring hope of slowing disease for UK patients (The Guardian, 2023-12-17T10:00:23+00:00)
“It has been a very long, hard road, but finally we have something positive to look at. That is very welcome.”

Alzheimer’s disease is triggered by the buildup of a protein called amyloid in the brain, although symptoms may not appear for decades after this accretion has
started. Scientists have tried for more than 20 years to find ways to stop amyloid from forming these plaques, in the hope this would stop the progression of
the disease.

Lecanemab, which is produced by Japanese pharmaceutical company Eisai, and donanemab, produced by Eli Lilly of the US, are the first medicines to achieve this
aim – though they only slow but do not ultimately halt the disease’s progression.

Graeme Armstrong with wife Trina, who has a rare form of Alzheimer’s.

Both drugs are to be considered for approval in the UK next year.
</item 10>

<item 11>
How ego and fear fuelled the rise of artificial intelligence (The Age, 2023-12-09T18:30:00+00:00)
By the end of 2012, Google and Facebook were angling to acquire the London lab, according to three people familiar with the matter. Hassabis and his co-founders
insisted on two conditions: No DeepMind technology could be used for military purposes, and its AGI technology must be overseen by an independent board of
technologists and ethicists.

Google offered $US650 million. Zuckerberg of Facebook offered a bigger payout to DeepMind’s founders but would not agree to the conditions. DeepMind sold to
Google. Zuckerberg was determined to build an AI lab of his own. He hired Yann LeCun, a French computer scientist who had also done pioneering AI research, to
run it. A year after Hinton’s auction, Zuckerberg and LeCun flew to Lake Tahoe for the same AI conference. While padding around a suite at the Harrah’s casino
in his socks, Zuckerberg personally interviewed top researchers, who were soon offered millions of dollars in salary and stock. AI was once laughed off.
</item 11>

<item 12>
We could end the AIDS epidemic in less than a decade. Here's how. (Live Science: The Most Interesting Articles, 2023-12-01T12:00:17+00:00)
That's partly because kids aren't typically included in initial clinical trials for treatments, so there are relatively few child-friendly formulas, Abdool
Karim said. The preferred treatment for children, a tablet that dissolves in water , was just approved in 2021 and has been adopted only recently in many
countries . However, most other HIV drugs for kids taste bad, are difficult to swallow or must be taken several times a day, UNAIDS notes , so improving these
formulations could make their HIV regimens easier to maintain.

Long-acting ART options — meaning those that don't require daily pills — are nonexistent for children under 12, Gandhi said. To help make long-acting ART
suitable for young children, the National Institutes of Health is supporting research into how to best adapt drugs approved for adults, she noted. But that
grant opens in 2024, so it's unclear if it could make a dent before 2030.
</item 12>

<item 13>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
This comprehensive, multi-layered approach to security ensures that patient information remains confidential and secure at all times.”

Wilkins added that its encryption keys are generated on the fly within their production environment and securely stored. No individual has direct access to the
keys. Data is transmitted using TLS 1.3 encryption, while data at rest is secured with AES-256 encryption. User passwords undergo hashing with PBKDF2 utilizing
SHA256. The company uses automated tools such as Scan Hawk and Synk to test its security and provide code vulnerability assessments. He notes that their code is
subject to peer reviews, and the company uses the Coalition Cybersecurity and Stendard to provide a final layer of external review.

It’s worth applauding Keep Lab’s security and privacy measures. The above shows a company that’s proud of its efforts and is comfortable making them public.

Cooling meds is next for Keep

With its first product shipping to consumers, Keep Labs is exploring raising capital at the end of 2023 or early 2024.
</item 13>

<item 14>
Dangerous 'superbugs' are a growing threat, and antibiotics can't stop their rise. What can? (Live Science: The Most Interesting Articles,
2023-10-01T11:00:46+00:00)
This cost might be a decrease in virulence or an increased vulnerability to antibiotics.

(Image credit: Graphic made by Olha Pohrebniak via Getty Images. Adapted by Live Science.)

To date, phage therapy has mostly been tested through a regulatory framework known as "compassionate use" in patients like the Brussels Airport bombing victim,
whose infections had no other treatment options. Phage therapy has shown success in these settings, and in a recent observational study of 100 patients who
received phages alongside antibiotics.

So far in clinical trials, though, phage therapy generally hasn't worked better than standard antibiotics or a placebo. Topline results from two recent trials
hint at the treatment's effectiveness in specific lung and foot infections, but the full results have yet to be released.

Success in future trials will be key to getting phages into the clinic, Turner said.
</item 14>

<item 15>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Diabetes

Antidiabetic treatment kicked off with the discovery of the first animal-made insulin around a century ago. From there, innovation brought forth insulin
synthesised from humans, synthetic insulins, longer and shorter acting insulins.

Apart from pills and the ever-reliable metformin, three leading categories operate in anti-diabetes. There are Dipeptidyl Peptidase IV inhibitors (DPP-IVs
Januvia/Janumet), Sodium-glucose Cotransporter-2 Inhibitors (SGLT2s Jardiance, Farxiga) and Glucagon-like peptide-1 receptor agonists (GLP-1RAs Trulicity,
Victoza, Ozempic).

GLP-1RA is inching over the other categories with improved glycemic control in clinical trials.
</item 15>

<item 16>
Could CRISPR cure HIV someday? (Live Science: The Most Interesting Articles, 2023-11-30T21:34:30+00:00)
Additionally, experts told Live Science that even though the ongoing trial hints that the therapy has a positive safety profile, we still don't know whether one
dose can effectively target latent HIV cells and whether it can control HIV in humans.

"It is crucial to approach this with caution," Herrera-Carrillo said. "While optimism about being on the right track is justified, it's important to recognize
the substantial work that still needs to be done."

The clinical trial will next test additional doses of EBT-101 for safety and then determine whether the virus stays suppressed when patients are taken off cART.
cART therapies pump the brakes on HIV replication, so the only way to determine whether the latent cell reservoirs have been disabled is to temporarily lift
those brakes.

Interruptions to HIV treatment are necessary to determine whether a patient is in remission — as has occurred in the few people cured of HIV — but in general,
purposeful treatment interruptions have been debated due to their inherent risks.
</item 16>

<item 17>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
"Also, we could not look at risk with individual GLP-1 drugs, but this is probably a class effect of these drugs."

OZEMPIC-WEGOVY PILL MAY BE ON THE WAY: TRIAL SHOWS PROMISING RESULTS FOR NEW WEIGHT LOSS TABLET

The researchers also did not determine whether certain groups were at higher risk of this adverse side effect, but Etminan said he suspects that those with
preexisting GI conditions might be more susceptible.

California-based cardiologist Dr. Ernst von Schwarz, author of "The Secrets of Immortality," was not involved in the study but noted that it confirmed a higher
prevalence of pancreatitis, gastroparesis and bowel obstruction in patients on GLP-1 agonists.

"On the other hand, these drugs have been shown to reduce the risk of cardiovascular events as shown for Ozempic in 2016 in diabetics and in 2023 for Wegovy,"
he said in an interview with Fox News Digital.
</item 17>

<item 18>
Could CRISPR cure HIV someday? (Live Science: The Most Interesting Articles, 2023-11-30T21:34:30+00:00)
Now, they're testing their EBT-101 targeting strategy in humans in an early-stage clinical trial that primarily focuses on the safety of the treatment. Initial
results from three treated patients showed no toxic effects or serious adverse events. All of the patients' HIV is currently suppressed with cART.

"The initial safety results are promising because no adverse outcomes have been observed to date," said Hope, whose lab studies the mechanisms behind HIV
infections. "But more time is needed to be sure because of the way genetic off-target mutations can take years to manifest into complications," he added.

Off-target effects of CRISPR refer to when the CRISPR molecule alters DNA at sites other than those targeted. These unintended snips have long been a worry for
researchers designing CRISPR treatments, so they'll be something to watch for with EBT-101, especially since the treatment targets multiple sites in the genome
.
</item 18>

<item 19>
Could CRISPR cure HIV someday? (Live Science: The Most Interesting Articles, 2023-11-30T21:34:30+00:00)
Following these tests, EBT-101 trial participants will be enrolled in a long-term follow-up study for 15 years following their initial dose to check for
long-term adverse effects. So the data is on its way, but will take years to arrive.
</item 19>

<item 20>
We could end the AIDS epidemic in less than a decade. Here's how. (Live Science: The Most Interesting Articles, 2023-12-01T12:00:17+00:00)
Viral suppression also nearly eliminates HIV spread to babies during pregnancy or childbirth , greatly reduces spread via breastfeeding and likely lowers spread
from sharing syringes.

We also have powerful medicines that prevent HIV-negative people from contracting the virus if exposed. Known as pre-exposure prophylaxis (PrEP), these drugs
are available as daily pills. There's also an injectable drug called cabotegravir (brand name Apretude) that's given bimonthly. Some African countries have also
licensed a vaginal ring for HIV prevention ; it's less effective than PrEP pills but works for a full month. And condom use and voluntary male circumcision also
cut transmission.

By 2014, there was strong consensus that the drugs we had could end the AIDS epidemic. But those drugs weren't being rolled out fast enough to head off rebounds
in infection, UNAIDS cautioned.
</item 20>

<item 21>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
However, with a “traditional” approval for Eisai-partnered lecanemab for Alzheimer’s (compared to accelerated approval for adacanumab), Biogen has the first
approved treatment, putting adacanumab on the backburner.

Cognitive function improvement is a critical marker for Alzheimer’s treatment and lecanemab delivers lower degeneration compared to placebo on this count. The
treatment reduced clinical decline by 27 per cent at 18 months on clinical dementia scoring and on daily living scale delivered a 37 per cent improvement
compared to placebo. As is evident, the development is satisfactory but a lot more progress is left to be made on Alzheimer’s treatment curve.

Takeaways for Investors

Analysing pharma stocks in the US rests on three factors: drugs about to expire, drugs in ramping up stage and the pipeline.
</item 21>

<item 22>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
Wilkins continues to talk to customers. The company has an active beta program with 150 users, and he calls the top 10 users weekly to better understand their
usage. He’s discovered people are now using their Keep for other critical items like keys, passports and cash. He believes these additional use cases show users
trust the device.

With Wandzura leading the company and with gobs of customer feedback, Keep Labs started exploring an enterprise offering focused on medication adherence along
with harm reduction.

The company became part of the McKesson Digital Health Network in Canada to provide real-time data about whether patients are taking their medication. Keep Labs
also has a partnership with Savvy Cooperative to give away free Keep devices to patients who are living with chronic conditions. These partnerships provide an
invaluable feedback loop of front-line patients interacting with their devices.

“Let’s make it super easy to deploy to individuals who need support,” Wilkins said.
</item 22>

<item 23>
We could end the AIDS epidemic in less than a decade. Here's how. (Live Science: The Most Interesting Articles, 2023-12-01T12:00:17+00:00)
For instance, the number of people taking PrEP pills rose more than tenfold from 2019 to 2022. But cabotegravir, a potential game changer, is not yet widely
used due to its high cost — $3,700 per dose in the U.S. The drug's nonprofit price will be around $30 a dose, the drug's maker recently told the South African
news outlet Bhekisisa , and generic versions will be manufactured in coming years . But the current high price means HIV programs have yet to fold cabotegravir
into their budgets, Landovitz said.

"There's still not a drop of cabotegravir to be had anywhere in Africa," where some of the highest rates of new HIV infections occur, Abdool Karim said.

And regardless of the type of ART they take, a patient should have their viral load checked regularly . In 2022, 21 million people underwent routine viral-load
testing, up from 6 million in 2015.
</item 23>

<item 24>
New Alzheimer’s drugs bring hope of slowing disease for UK patients (The Guardian, 2023-12-17T10:00:23+00:00)
However there are long waiting times – up to two years on average – for appointments at these centres.

In addition, diagnosing Alzheimer’s and other forms of dementia is usually based on pen-and-paper tests, followed by lumbar punctures and brain scans before a
final diagnosis.

About 65% of cases are confirmed this way. The remaining third of dementia cases are never diagnosed. Yet patients can only expect to receive treatments –
including the new drugs – if their condition is identified.

Eleanor Mackenzie-Smith’s father, Mike, has young-onset Alzheimer’s. His first symptoms were spotted 17 years ago, when Eleanor was 11. “However, it took over
10 years from the start of his symptoms and four separate tests between 2009 and 2017 to get my dad’s final diagnosis, when he was 65. It was distressing not
knowing what was happening. Too many families, like mine, have had to watch as dementia takes hold of our loved ones while we are left without a diagnosis and
the support and access to treatments.”
</item 24>

<item 25>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
The US is the largest pharmaceutical market in the world. By virtue of its size, its ideal IP protection laws, and deep-pocketed insurers, most of the
cutting-edge innovation in pharma tends to be concentrated here. For investors and general readers alike, one should be abreast of the latest pharmaceutical
innovation taking place overseas. Will a weight loss pill be a reality? When will HIV be cured? What is the future of cancer treatments?

Indian investors can access growth in manufacturing, banking, commodity, services or even IT in Indian markets; but for cutting-edge tech and pharmaceutical
exposure, the US is the place to look to.

Here, we highlight the largest unmet needs in medicine currently being addressed by US Big Pharma, such as Merck, Gilead, Eli Lilly, and also by big players
based in Europe — Novo Nordisk and Roche.

We also lay down the basic framework for investing in or assessing US pharma and the stocks that are in focus currently.
</item 25>

<item 26>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
While biosimilar launches will impact Keytruda’s sales in 2028, the rate of decline may be lower owing to strong physician preference for Keytruda.

Another important aspect to consider is the pipeline valuation. Here’s an example of how it is done. For instance, Biogen (and Eisai’s) Leqembi for Alzheimer’s
(AD) is expected to generate peak sales of $7 billion by 2030. It has announced a list price of $26,500 for annual course and we assumed 50 per cent rebate to
insurers on average here.
</item 26>

<item 27>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
The researchers could not assess whether the condition was temporary or permanent.

Compared to another weight loss drug , bupropion-naltrexone, those who took a GLP-1 agonist were 3.67 times more likely to develop stomach paralysis, had a 9.09
times higher risk of pancreatitis and were 4.22 times more likely to have bowel obstruction.

OZEMPIC, WEGOVY AND ALL THOSE CRAZY, VIVID DREAMS: IS THERE A CONNECTION?

For the cases of stomach paralysis, the researchers could not assess whether the condition was temporary or permanent.

"There are reports from other journalists where they have met patients whose symptoms have not gone away despite stopping the drugs," study co-author Dr. Mahyar
Etminan, associate professor in the Departments of Ophthalmology & Visual Sciences and Medicine at UBC, told Fox News Digital.

There are medications that can be used to help with the condition, he added.
</item 27>

<item 28>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
Popular weight loss drugs like Wegovy and Ozempic could increase the risk of stomach paralysis as well as several other serious gastrointestinal conditions ,
according to a study published Thursday in JAMA.

This was the first large epidemiological (disease-related) study to examine these adverse effects in non-diabetic patients using the drugs specifically for
weight loss, per a press release from The University of British Columbia (UBC).

The risk was linked to all semaglutides, a class of medications known as GLP-1 receptor agonists — including Ozempic (prescribed for diabetes management ),
Wegovy (prescribed for weight loss), Rybelsus (type 2 diabetes) and Saxenda (weight loss).
</item 28>

<item 29>
EU lawmakers bag late night deal on ‘global first’ AI rules (TechCrunch, 2023-12-09T02:28:09+00:00)
So I think we delivered.”

“We have always been questioned whether there is enough protection, whether there is enough stimulant for innovation in this text, and I can say, this balance
is there,” added Tudorache. “We have safeguards, we have all the provisions that we need, the redress that we need in giving trust to our citizens in the
interaction with AI, in the products in the services that they will interact with from now on.

“We now have to use this blueprint to seek now global convergence because this is a global challenge for everyone. And I think that with the work that we’ve
done, as difficult as it was — and it was difficult, this was a marathon negotiation by all standards, looking at all precedents so far — but I think we
delivered.”

The EU’s internal market commissioner, Thierry Breton, also chipped in with his two euro-cents — describing the agreement clinched a little before midnight
Brussels’ time as “historic”. “It is a full package. It is a complete deal.
</item 29>

<item 30>
Could CRISPR cure HIV someday? (Live Science: The Most Interesting Articles, 2023-11-30T21:34:30+00:00)
If an HIV infection is not treated, it can lead to acquired immunodeficiency syndrome (AIDS), which results in a severely weakened immune system and leaves the
infected person highly vulnerable to other infections, cancers and early death.

Combination antiretroviral therapies (cARTs) are the mainstay in HIV treatment and limit the virus' replication, thus extending people's lives to near-normal
lengths and cutting their chance of spreading HIV . However, these therapies must be taken for a lifetime and fall short of being a cure .

"The existing challenge in HIV treatment lies in the virus creating resilient genetic reservoirs within human cells," Elena Herrera-Carrillo , an associate
professor of infectious disease at Amsterdam University Medical Centers, told Live Science. Herrera-Carrillo's lab focuses on using CRISPR to edit cells that
harbor HIV reservoirs, despite ongoing cART therapy. This phenomenon is known as "latent HIV" and occurs when the virus infects a type of immune cell called
CD4+ memory T cells, which can persist for decades .
</item 30>

<item 31>
EU says incoming rules for general purpose AIs can evolve over time (TechCrunch, 2023-12-11T17:57:55+00:00)
Whether this is capturing GPT-4 or Gemini or others we are not here now to assert — because also, in our framework, it is the companies that would have to come
and self assess what the amount of FLOPs or the computing capacity they have used. But, of course, if you read the scientific literature, many will point to
these numbers as being very much the most advanced models at the moment. We will see what the companies will assess because they’re the best placed to make this
assessment.”

“The rules have not been written keeping in mind certain companies,” they added. “They’ve really been written with the idea of defining the threshold — which,
by the way, may change because we have the possibility to be empowered to change this threshold on the basis of technological evolution. It could go up, it
could go down and we could also develop other benchmarks that in the future will be the more appropriate to benchmark the different moments.”
</item 31>

<item 32>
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
</item 32>

<item 33>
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
</item 33>

<item 34>
New Alzheimer’s drugs bring hope of slowing disease for UK patients (The Guardian, 2023-12-17T10:00:23+00:00)
Both drugs are to be considered for approval in the UK next year. The Medicines & Healthcare products Regulatory Agency (MHRA) will first decide if they are
safe and effective, then the National Institute for Health and Care Excellence (Nice) will rule on whether they offer value for money.

Both medicines are expensive – lecanemab costs about $25,000 (£19,700) a year – and are given by regular intravenous infusions. “That is a challenge from a
health-service point of view, because you need to find the space and time to put someone in an infusion suite to treat them,” added Thomas.

However, the main problem facing doctors is the difficulty involved in pinpointing dementia not just in its early stages but even in its later phases. Most
cases are first presented to GPs, who will then refer patients to memory clinics for a dementia test. However there are long waiting times – up to two years on
average – for appointments at these centres.
</item 34>

<item 35>
New Alzheimer’s drugs bring hope of slowing disease for UK patients (The Guardian, 2023-12-17T10:00:23+00:00)
People in Britain could benefit from a key medical breakthrough next year. They may be given access to the first drugs ever developed to slow the impact of
Alzheimer’s disease.

The first of these medicines – lecanemab – was recently approved in the US and Japan, where treatments using it have already been launched. A second drug,
donanemab, is expected to follow soon, and next year it is anticipated that the UK medical authorities will consider both of them for approval in Britain.

The prospect has raised hopes that, after years of effort, scientists may be closing in on ways to directly tackle the UK’s dementia crisis. About a million
people are living with the condition in this country, and this is expected to rise to about 1.7 million by 2040 – with potentially grim consequences. Last year
dementia took the lives of 66,000 people in England and Wales, and it is now the leading cause of death in Britain, with Alzheimer’s accounting for two-thirds
of cases.
</item 35>

<item 36>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
The European Union’s home affairs commissioner, Ylva Johansson, has confirmed the Commission is investigating whether or not it broke recently updated digital
governance rules when her department ran a microtargeted political ad campaign aiming to drive support for a controversial child sexual abuse material
(CSAM)-scanning proposal she’s spearheading.

But at a committee hearing in the European Parliament today she deflected MEPs’ enquiries for her to give more details about the ad campaign.

The governance regulation concerned is the Digital Services Act (DSA), which includes provisions relating to online advertising — including a prohibition on the
use of sensitive personal data, such as political opinions, for targeting ads. While the ads in question ran on X (formerly Twitter) — which is already expected
to be compliant with the DSA, having been designated by the Commission as a so-called Very Large Online Platform (VLOP) back in April.

The Commission itself, meanwhile, not only proposed this pan-EU law but is responsible for oversight of VLOPs’ DSA compliance.
</item 36>

<item 37>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
"The achieved weight loss using GLP-1 agonists, as well as the improved glucose control, seem to have significant benefits on cardiovascular outcomes, but
patients need to be informed about the relatively small incidence of abdominal side effects as seen in this cohort study," said von Schwarz.

"The benefits on cardiovascular risks , however, appear to outweigh the risks of side effects."

The U.S. Food and Drug Administration (FDA) lists "ileus" as a potential side effect of Ozempic.

Ileus is the inability of the intestine (bowel) to contract normally and move waste out of the body, according to Mayo Clinic.
</item 37>

<item 38>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Treatment regimens are now not just restricted to glycemic control. Novo Nordisk’s Semaglutide, a leading GLP-1RA regimen, has shown in studies that it can
reduce an adverse cardiovascular event by 20 per cent in overweight patients. In Type-2 diabetes patients, Sema’s study to show improved outcomes in chronic
kidney disease was successful even on interim analysis.

Semaglutide, branded as Wegovy, showed a 17-18 per cent weight loss sustained over 68 weeks’ trial for obese patients treated with Wegovy. This has created a
flutter as Pfizer, Eli Lilly and others have joined the race in the category.

Convenience is another important dimension on which anti-diabetes treatments place a significant weight. Once-a week insulin, Ozempic, has been approved and
once-a-week long-acting basal analogue is in the works.
</item 38>

<item 39>
New Alzheimer’s drugs bring hope of slowing disease for UK patients (The Guardian, 2023-12-17T10:00:23+00:00)
Until now doctors have only been able to prescribe medicines that help patients manage their symptoms, so the arrival of the first drugs that treat the actual
cause of the condition has been welcomed – although experts have warned that their use should be treated with some caution.

After decades of research, these are the first drugs to improve patients’ lives directly. If nothing else, they suggest we’re on the right road to tackling
Alzheimer’s

“The new drugs slow down the development of Alzheimer’s by six months to a year and are useful only for those in the early stages of the condition, so they are
certainly not miracle medicines,” said David Thomas, head of policy at Alzheimer’s Research UK.

“However, after decades of research, they are the first to improve patients’ lives directly, and that is a justifiable cause for excitement. If nothing else,
they suggest we are probably on the right road to tackling Alzheimer’s.”

This point was backed by neurologist Cath Mummery, of the Dementia Research Centre at University College London.
</item 39>

<item 40>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
The article is well worth a read, to figure out in which circumstances you can expect a decent return on investment on your event-going antics.

Today’s newsletter is going to be a bit more to the point than usual: I’m laid up at home with pneumonia (yes, I really am an 86-year-old grandmother.
Surprise!), so forgive the antibiotics-addled ramblings this week. I hope I’ll be back with non-pharmaceutically-enhanced ramblings next week.

Artificial intelligence: Y’all just can’t get enough

Our most-read stories consistently continue to be about AI. No big surprise, perhaps, the AI hype cycle continues apace. This week there’s been a bunch of
stories about the seedy underbelly of AI, including how humans are part of the problem, continuing to trick AI systems into generating boobs and 9/11 memes. Oh,
humans. We spoke with investors to figure out whether the future of AI has hope for us beyond daft memes. (Spoiler alert: Yes.)
</item 40>

<item 41>
Dangerous 'superbugs' are a growing threat, and antibiotics can't stop their rise. What can? (Live Science: The Most Interesting Articles,
2023-10-01T11:00:46+00:00)
PNAs cannot enter bacterial cells on their own, though, so they're typically attached to other peptides that easily pass through the bacterial cell wall.

By targeting proteins that cells cannot change without harming themselves, PNAs can avoid triggering drug resistance, Beisel explained. The engineered molecules
could also be made to target proteins that directly contribute to antibiotic resistance, for example, the efflux pumps used to push antibiotics out of cells or
the enzymes capable of disabling the drugs. By emptying a germ's drug resistance tool kit, PNAs can then make it vulnerable to standard treatments.

One approach for killing bacteria is to use lysins, or enzymes that tear open bacterial cell membranes and cause the microbes' contents to spill out. (Image
credit: KATERYNA KON/SCIENCE PHOTO LIBRARY via Getty Images)

Antibacterial PNAs are still being tested in lab dishes and animals and have not yet moved into human trials.
</item 41>

<item 42>
Meta and IBM form an AI Alliance, but to what end? (TechCrunch, 2023-12-05T13:58:12+00:00)
In addition to academic partners such as the University of Tokyo, UC Berkeley, the University of Illinois, Cornell and the aforementioned Imperial College
London and Yale, Sony, ServiceNow, the National Science Foundation, NASA, Oracle, the Cleveland Clinic and Dell have pledged their participation in some form.

MLCommons, the engineering consortium behind MLPerf, the benchmarking suite used by major chip manufacturers to evaluate their hardware’s AI performance, is
also a founding AI Alliance member. So are LangChain and LlamaIndex, two creators behind some of the more widely used tools and frameworks for building apps
powered by text-generating AI models.

But without the participation of so many major AI industry players — and lacking deadlines or even concrete objectives — can the AI Alliance succeed? What would
success look like, even?

Beats me.

The vast number of competing interests — from healthcare networks (Cleveland Clinic) to insurance providers (Roadzen) — won’t make it easy for the Alliance’s
members to coalesce around a single, united front.
</item 42>

<item 43>
Sleepy tea, counting backwards and dense earplugs: Inside the lives of insomniacs (The Independent - Life and Style, 2023-10-01T08:55:56+00:00)
Rosie Davies-Smith, a PR consultant, says she has spent more than £600 on a variety of treatments, including a combination of doctor-prescribed and
over-the-counter medications (Getty Images)

As with many other mental health disorders, therapy can often provide long-term relief from insomnia. The most effective of these therapies is Cognitive
Behavioural Therapy for Insomnia (CBTI),” says Dr Browning, describing it as a “complete cure” that a lot of people don’t know about. “Different from CBT for
depression or CBT for anxiety, CBTI works by addressing the negative thoughts and worries that perpetuate insomnia.”

Other avenues of treatment are also proving increasingly fruitful. A new drug called Quviviq was just approved by the NHS last week. Dr Browning is optimistic
about the “exciting” new medication, explaining that it acts in a very different way to other sleeping pills, which “knock you out” but cause people to develop
a tolerance.
</item 43>

<item 44>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
"Given the wide use of these drugs, these adverse events, although rare, must be considered by patients thinking about using them for weight loss."

The company provided the below statement to Fox News Digital on Friday, Oct. 6.

"At Novo Nordisk, patient safety is a top priority. We work closely with the U.S. Food and Drug Administration to continuously monitor the safety profile of our
medicines. The FDA-approved product labeling for Novo Nordisk’s GLP-1RA medicines indicated for use in weight management (Saxenda and Wegovy) includes
information about their potential side effects, including pancreatitis, acute gallbladder disease, ileus and delayed gastric emptying."

"Similar information is included in the product labeling for our GLP-1RA medicines indicated for the treatment of type 2 diabetes (Ozempic, Rybelsus and
Victoza)," the statement went on.
</item 44>

<item 45>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
Keep Labs built a lockable storage container for medicine, and it doesn’t matter if the meds come in bottles, boxes or dime bags. The Keep is designed to hold
them safely and track their use. The company launched in 2019, won — and lost — an innovation award at CES 2020, and this week started shipping its first
product to consumers.

The Keep device is lovely. I have a test unit sitting on my bathroom vanity, and it looks more like a smart speaker than a secure box. There’s a clock on the
front and a soft matte finish. Click a button in the app, and the lid opens, revealing a space to hold about six bottles of pills. Or, with secure mode
disabled, a double tap on the front opens the device without needing a smartphone.

Take a pill or two? The Keep uses a sophisticated scale to detect the bottles that were returned just a little bit lighter, and this is recorded in the app.
Didn’t take your meds?
</item 45>

<item 46>
New Alzheimer’s drugs bring hope of slowing disease for UK patients (The Guardian, 2023-12-17T10:00:23+00:00)
It took 10 years for Mike Mackenzie-Smith to get a diagnosis of young-onset Alzheimer’s.

Another grim illustration of the problem facing patients is provided by Graeme Armstrong. His wife, Trina, began having trouble recognising faces and reading
telephone numbers in 2006 and was told, after a CT scan three years later, that she had probably had a stroke – although her symptoms did not suggest such a
diagnosis. It took another three years before she was diagnosed with posterior cortical atrophy, a rare variant of Alzheimer’s disease that affects the way the
brain interprets information from the eyes.

“Had we had an accurate diagnosis four years earlier, Trina could have been placed on the correct medication, which may have been more effective and helped her
day to day,” Armstrong said.

One solution sought by doctors involves the creation of blood tests which could pinpoint the disease quickly and effectively. “These are under research, but we
are several years away from having them in widespread use,” said Thomas.
</item 46>

<item 47>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
OZEMPIC DIABETES AND WEIGHT LOSS MEDICATION UNDER INVESTIGATION AFTER A FEW REPORTS OF SUICIDAL THOUGHTS

Stomach paralysis, officially known as gastroparesis, prevents the nerves and muscles in the stomach from moving food into the small intestine, which keeps
digestion from occurring, as described on Cleveland Clinic’s website.

In addition to stomach paralysis, the drugs were linked to a greater risk of pancreatitis (inflammation of the pancreas) and bowel obstruction, which prevents
food from passing through the small or large intestine, the release stated.

UBC researchers examined the health insurance claim records for approximately 16 million U.S. patients who were prescribed Ozempic, Wegovy or either semaglutide
or liraglutide medications across a 14-year span (between 2006 and 2020).

The researchers could not assess whether the condition was temporary or permanent.
</item 47>

<item 48>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Keytruda and Opdivo (from Bristol-Myers Squibb) that target PD-1 and Tecentriq (a PD-L1 inhibitor by Roche) can stop T-cells from switching off — by blocking
the PD-1/PD-L1 interaction between a cancer cell and a T-cell. This allows for normal immune action on cancer cells.

However, mABs have not had a high success rate. Treatment-resistant patient cohorts to mABs stood considerably high at 70-80 per cent.

Combining the chemo route of toxicity and mABs’ targeted actions on cancer cells are Antibody Drug Conjugates or ADCs. These rely on an mAB to target cancer
cells and then release the cytotoxin into the cancer cells. The link to join the mAB and the toxin makes ADCs a three-part drug.
</item 48>

<item 49>
Dangerous 'superbugs' are a growing threat, and antibiotics can't stop their rise. What can? (Live Science: The Most Interesting Articles,
2023-10-01T11:00:46+00:00)
So, once administered to a patient, "the CRISPR machinery gets into a set of cells, but only those that have the sequence or sequences you picked will be
attacked and killed."

How do you get CRISPR-Cas into the right bacteria? Various research groups are testing different delivery methods, but at present, the best strategy seems to be
loading CRISPR machinery into a phage that infects the target bacterium, Beisel said.

Related: Scientists invent 'shape-shifting' antibiotic to fight deadly superbugs

Beisel is a co-founder and scientific adviser of Locus Biosciences, a biotech company that's currently testing a CRISPR-enhanced phage therapy in a midstage,
roughly 800-person trial. This approach couples the bacteria-killing prowess of phages with the ability of CRISPR-Cas to destroy essential bacterial genes.
</item 49>

<item 50>
6 VCs explain how startups can capture and defend marketshare in the AI era (TechCrunch, 2023-10-13T20:01:40+00:00)
Do you expect startups to build striated solutions for individual layers of the LLM stack, or pursue a more vertical approach?

While there are startups specializing in parts of the stack (like Pinecone), Valor’s focus is on applied AI, which we define as AI that is solving a customer
problem. Saile.ai is a good example — it uses AI to generate closeable leads for the Fortune 500. Or Funding U using its own trained dataset to create a more
useful credit risk score. Or Allelica, using AI on treatment solutions applied to individual DNA to find the best medical treatment for you personally in a
given situation.

Companies like Datadog are building products to support the expanding AI market, including releasing an LLM observability tool. Will efforts like what Datadog
has built (and similar output from large/incumbent tech powers) curtail the market area where startups can build and compete?

Tools like Datadog can only help the acceptance of AI tools if they succeed in monitoring AI performance bottlenecks.
</item 50>

<item 51>
We could end the AIDS epidemic in less than a decade. Here's how. (Live Science: The Most Interesting Articles, 2023-12-01T12:00:17+00:00)
Plus, in some countries, HIV services require parental consent, which can also reduce girls' access to prevention and treatment.

Improving girls' access to discreet prevention services as well as sex education — both in and out of school — will be key to reducing their HIV rates.
Cabotegravir, which is "stunningly effective against vaginal acquisition of HIV," could be a powerful tool for HIV prevention in women, Landovitz said.

Representatives of HIV organizations march along Whitehall in London, England on March 18, 2023, calling for an end to the stigma that still surrounds HIV.
(Image credit: Mark Kerrison / Contributor viaGetty Images)

Other populations that are far from the targets include transgender people with HIV, an estimated 44% of whom are on ART, and HIV-positive men who have sex with
men, who have 78% ART coverage. In addition, just 65% of HIV-positive sex workers and 69% of HIV-positive people who inject drugs take ART.
</item 51>

<item 52>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Considering the 6 million patients in AD in the US, assuming 50 per cent are mild to moderate (applicable group according to FDA label) and 15 per cent on
treatment by year 7, the drug alone can rake in $12 billion (halved to account for Eisai’s share) by 2030 in cumulative sales for a company whose market cap is
$33 billion trading at 14 times FY24 EPS.
</item 52>

<item 53>
How ego and fear fuelled the rise of artificial intelligence (The Age, 2023-12-09T18:30:00+00:00)
Musk agreed. But it was pretty clear that his Google guests were not prepared to embark on a redistribution of (their) wealth. Schmidt said he thought the
worries were completely overblown. In his usual whisper, Page agreed. AI would create more jobs than it took away, he argued. Eight months later, DeepMind had a
breakthrough that stunned the AI community and the world. A DeepMind machine called AlphaGo beat one of the world’s best players at the ancient game of Go. The
game, streamed over the internet, was watched by 200 million people across the globe. Most researchers had assumed that AI needed another 10 years to muster the
ingenuity to do that. Demis Hassabis, right, co-founder of DeepMind, with South Korean professional Lee Se-dol. Lee played Go against the DeepMind machine
AlphaGo in March 2016. Credit: EPA

Rationalists, effective altruists and others who worried about the risks of AI claimed the computer’s win validated their fears.
</item 53>

<item 54>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
The link to join the mAB and the toxin makes ADCs a three-part drug.

The three parts involved in this process, along with the fact that several mABs are available, have opened the ADC market. Compared to mABs, ADC market is
dominated by smaller players. Gilead acquired Immunomedics for $20 billion for its leading ADC - Trodelvy; Roche’s leading drug trastuzumab (Herceptin) for
breast cancer is now paired with a cytotoxin and branded as Kadcyla, which is expected to generate peak sales of $3-4 billion over the next two years. Merck
paid $4 billion in upfront payments to Daiichi Sankyo to collaborate on ADC. The US FDA has approved 10 ADCs for cancer treatment, and more than 80 ADCs are
under clinical trials.

Another route of targeting cancer cells is CAR-T therapies.
</item 54>

<item 55>
Dangerous 'superbugs' are a growing threat, and antibiotics can't stop their rise. What can? (Live Science: The Most Interesting Articles,
2023-10-01T11:00:46+00:00)
In 2019, antibiotic-resistant bacteria directly killed roughly 1.27 million people worldwide and contributed to an additional 3.68 million deaths. In the U.S.
alone, drug-resistant bacteria and fungi together cause an estimated 2.8 million infections and 35,000 deaths each year.

And the problem is getting worse: Seven of the 18 concerning bacteria tracked by the Centers for Disease Control and Prevention (CDC) are becoming more
resistant to common antibiotics considered essential for maintaining public health. Meanwhile, drug companies have been slow to make new antibiotics capable of
beating the microbes. Fewer than 30 antibiotics currently in the development pipeline target "priority" bacteria , as defined by the World Health Organization
(WHO), and most of those drugs are still vulnerable to resistance, just like their predecessors.

This table of select antibiotic-resistant bacteria demonstrates how rapidly important types of resistance developed after the approval and release of new
antibiotics. (Image credit: Centers for Disease Control and Prevention.
</item 55>

<item 56>
We could end the AIDS epidemic in less than a decade. Here's how. (Live Science: The Most Interesting Articles, 2023-12-01T12:00:17+00:00)
"We do have the tools to end AIDS as a public health threat. We do have the biomedical interventions," she said. "The challenge is, how do we all get to that
point?"

Related: Could CRISPR cure HIV someday?

Medicines known as pre-exposure prophylaxis (PrEP) suppress the amount of HIV in a person's blood until it's undetectable. (Image credit: The Times /
Contributor via Getty Images)

From the first treatment to ending AIDS

The first, imperfect HIV treatment , AZT (azidothymidine), was approved in 1987. Nearly four decades and more than 40 million AIDS-related deaths later, we're
still hunting for a vaccine and a cure for HIV, but our treatments have dramatically improved.

"We've had really powerful treatments, really, since 1996, but they just get better all the time," Dr.
</item 56>

<item 57>
5 myths about ketamine, the drug tied to Matthew Perry's death, according to doctors (FOX News - Health, 2023-12-19T01:50:33+00:00)
Buprenorphine, a drug that is prescribed to treat opioid use disorder , was in Perry’s system at the time of his death.

Guidelines to be published soon

ASKP3 announced that it will soon publish guidelines for safe use of the drug.

"In the wake of Matthew Perry’s autopsy report, we are committed to creating and publishing guidelines for at-home ketamine use, which should only be practiced
with a very specific patient profile and only in the context of a close relationship with a physician and in-office follow-up," the organization said in a
released statement.

CLICK HERE TO GET THE FOX NEWS APP

It is important for people to recognize the distinction between different uses of the drug, according to Prashad.

"In reality, the ways in which ketamine is used for anesthesia versus depression versus abuse are all very different in terms of dosage and frequency."
</item 57>

<item 58>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
The pipeline will address NASH (untreated liver disease), hematology and other non-diabetic areas as well.

Abbvie, despite Humira’s patent loss by end 2023 ($22 revenue billion in 2022) will continue to be powered by Rinvoq and Skyrizi in autoimmune, apart from deep
pipeline assets. The Allergan acquisition, funded out of the cash flows from Humira as a replacement for Humira, can cushion the patent loss to an extent.

Analyst focus for Merck (12 times FY24 EPS) will start shifting to Keytruda’s likely patent loss in 2028. Despite the overhang, investors can accumulate the
stock on dips. The deep pipeline powered by Keytruda combinations in immunology, ADC and other cancers, and the balance sheet strength should support Merck’s
stock.
</item 58>

<item 59>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
Start by joining Dementia Research, a nationwide register that matches volunteers to research programmes.”

Even if your parents don’t require such intensive “parenting”, a simple supplement could help. A recent study from Columbia University involving 2,200 adults
aged 60 and over found that an inexpensive multivitamin formulated specifically for older people improved cognition, memory and focus. In fact, the results were
so marked that the researchers said the supplement could slow age-related memory decline by three years.

But while most of us can probably persuade our parents to take a multivitamin, suggesting they change their diet might be more complicated. Appetites fade as we
age, chewing becomes more difficult and those living alone don’t always feel inclined to cook. The important thing, say both Saunders and Laird, is that older
people consume plenty of protein.

“Older adults should be taking at least 1 to 1.5g of protein per kilogram of body weight,” says Laird.
</item 59>

<item 60>
EU lawmakers bag late night deal on ‘global first’ AI rules (TechCrunch, 2023-12-09T02:28:09+00:00)
However, as Mistral is currently still in an R&D and pre-training phase for their models, she said they would be excluded from even the low tier compliance
requirements.

This report was updated to include the response from the French digital ministry; link to the Council’s PR; and with additional details from the presser —
including remarks about how the law might apply to Mistral. We also added details on civil society’s response
</item 60>

<item 61>
We could end the AIDS epidemic in less than a decade. Here's how. (Live Science: The Most Interesting Articles, 2023-12-01T12:00:17+00:00)
And even if better drugs are widely available, "children are not going to be able to access antiretroviral therapy in a vacuum," said Dr. Anjali Sharma , a
professor of medicine who now studies complications of HIV at the Albert Einstein College of Medicine in New York and has studied ART adherence in different
settings.

"The pediatric care really has to be integrated with other services, potentially the mom's treatment or things that are going to work with the family as a
unit," she said.

Related: Kids under 5 with HIV are dying at high rates. Here's why.

The science is a first step, but access is what will translate its true potential and value. Quarraisha Abdool Karim, CAPRISA

Hitting the 95-95-95 target will also require better reaching teen girls and young women, especially with prevention and testing.
</item 61>

<item 62>
Could CRISPR cure HIV someday? (Live Science: The Most Interesting Articles, 2023-11-30T21:34:30+00:00)
Scientists have been experimenting with how to use CRISPR to treat and potentially cure HIV since the gene-editing tool was developed.

In an ongoing clinical trial , researchers are testing whether just one dose of a new gene therapy that might effectively cure human immunodeficiency virus (
HIV ) infections is safe in humans.

The therapy, named EBT-101, involves using CRISPR-Cas9 gene editing to treat HIV. This potential treatment strategy has been studied in animal models since the
development of CRISPR-Cas9 in 2012. However, this is the first time such a gene-editing treatment for HIV has been tried in humans. The latest data from the
trial suggest that EBT-101 is safe at the doses tested, but we don't yet know if it cures HIV.

According to the United Nations Programme on HIV/AIDS (UNAIDS) , approximately 39 million people globally were living with HIV in 2022, and there were about
630,000 AIDS-related deaths that year, making HIV a continued public health burden.
</item 62>

<item 63>
Could CRISPR cure HIV someday? (Live Science: The Most Interesting Articles, 2023-11-30T21:34:30+00:00)
cART therapies can suppress viral replication, but if the treatment is interrupted, "the dormant proviruses can reactivate, making a cure elusive,"
Herrera-Carrillo told Live Science.

CRISPR works by targeting and cleaving specific sequences of DNA from the genome; a "guide" leads CRISPR's famous "molecular scissors" to the targeted gene.
This either deactivates the gene or allows it to be removed and swapped for different DNA. Research groups believe this strategy could be effective in removing
latent HIV infections, because it can target the viral DNA embedded in the genome, rather than only stopping replication.

Using CRISPR for HIV gene therapy has shown promise in several test-tube studies, a 2020 review in The Journal of Clinical Investigation notes. Various groups
have been working to bring the therapies from test tubes to human patients — and that brings us to EBT-101.

Related: The world's 1st CRISPR therapy has just been approved.
</item 63>

<item 64>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
With positive impact on non-glycemic aspects as well including weight loss, cardiac events and kidney functions, GLPs will witness more product innovation and
R&D commitment in the short term.

GLP-1 is a normal peptide released by the intestine in response to a meal. This binds to GLP-1 receptors in the pancreas and activates insulin production, which
is impaired in Type-2 diabetes patients. GLP-1 receptor agonists are external agents that bind to the GLP-1 receptors and elevate insulin secretion by the
pancreas. But, GLP-1 receptors are also found in kidney, lung, heart, skin, immune cells, and several other tissues. This allows GLP-1RA to attain a multi-modal
result, which improves cardiac and renal outcomes, and aids weight loss slower gastric emptying by binding to intestinal receptors. This feature separates
GLP-1RA from other modes.

Treatment regimens are now not just restricted to glycemic control.
</item 64>

<item 65>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
There are medications that can be used to help with the condition, he added.

Although these complications were rare, the researchers found them concerning, given that millions of people are using these medications worldwide.

The number of people in the U.S. using GLP-1 agonists for either diabetes or obesity reached 40 million in 2022, they noted.

"These drugs are becoming increasingly accessible, and it is concerning that, in some cases, people can simply go online and order these kinds of medications
when they may not have a full understanding of what could potentially happen," said first author Mohit Sodhi, a graduate of UBC’s experimental medicine program,
in the release.

The number of people in the U.S. using GLP-1 agonists for either diabetes or obesity reportedly reached 40 million in 2022.

"Given the wide use of these drugs, these adverse events, although rare, must be considered by patients thinking about using them for weight loss."
</item 65>

<item 66>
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
</item 66>

<item 67>
EU lawmakers bag late night deal on ‘global first’ AI rules (TechCrunch, 2023-12-09T02:28:09+00:00)
The 🇪🇺 AI Act is a global first. A unique legal framework for the development of AI you can trust. And for the safety and fundamental rights of people and
businesses. A commitment we took in our political guidelines – and we delivered. I welcome today's political agreement. — Ursula von der Leyen (@vonderleyen)
December 8, 2023

Prohibitions

Full details of what’s been agreed won’t be entirely confirmed until a final text is compiled and made public, which may take some weeks. But a press release
put out by the European Parliament confirms the deal reached with the Council includes a total prohibition on the use of AI for:

biometric categorisation systems that use sensitive characteristics (e.g.
</item 67>

<item 68>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
"Novo Nordisk stands behind the safety and efficacy of all of our GLP-1RA medicines when used consistent with the product labeling and approved indications."

CLICK HERE TO GET THE FOX NEWS APP

Novo Nordisk continued, "With respect to the study, as the authors acknowledge, the study has limitations, including potential confounding by indication and by
other factors."

The company added, "It is also important to note that the study analyzed data collected during the period between 2006 and 2020. During this time, Wegovy was
not on the market; Saxenda was first approved in December 2014. In addition, Victoza was FDA-approved in January 2010 and Ozempic was FDA-approved in December
2017."

Daniella Genovese of Fox News Digital contributed to this report.
</item 68>

<item 69>
Could CRISPR cure HIV someday? (Live Science: The Most Interesting Articles, 2023-11-30T21:34:30+00:00)
Related: The world's 1st CRISPR therapy has just been approved. Here's everything you need to know

HIV infects immune cells in the body. (Image credit: KATERYNA KON/SCIENCE PHOTO LIBRARY via Getty Images)

All about EBT-101

According to a recent presentation at the annual meeting of the European Society for Gene and Cell Therapy in Brussels, EBT-101 uses multiple guides to target
multiple sites in the genome and snip out large sections of latently integrated HIV DNA. This stops HIV from replicating.

Kamel Kahlili , a professor of neurovirology and gene editing at Temple University and co-founder of Excision BioTherapeutics , has been working with the
company to develop EBT-101 for a decade. In 2020 and 2023 , Khalili and his team published reports that showed that EBT-100, a precursor to EBT-101, safely
targeted and removed HIV DNA in infected primates.
</item 69>

<item 70>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
CLICK HERE TO SIGN UP FOR OUR HEALTH NEWSLETTER

In August, a Louisiana woman sued Novo Nordisk, the manufacturer of Ozempic and Wegovy, and Lilly, which makes another GLP-1 agonist, Mounjaro, claiming that
the companies "downplayed the severity of gastrointestinal events caused by Ozempic and Mounjaro — never, for example, warning of the risk of gastroparesis
(‘paralyzed stomach’) or gastroenteritis."

The woman, who used Ozempic for more than a year before switching to Mounjaro last month, alleged she was "severely injured as a result" of using both drugs,
the suit stated.

In a statement at the time, a spokesperson for Novo Nordisk told FOX Business that gastrointestinal events "are well-known side effects of the GLP-1 class" and
"are mild to moderate in severity and of short duration."
</item 70>

<item 71>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
The study authors concluded that digital engagement – whatever the device – protects the brain. These findings reflect earlier studies that discovered that
older people who made active use of technology were less likely to get dementia.

Dr Eamon Laird, researcher in health and ageing at Limerick university, agrees that we should be encouraging older parents to try new things. And the further
out of their comfort zone they feel, the better. “It’s always good to keep the mind active and fresh,” he told me. “New challenges can help build and maintain
new brain connections and can be good for brain and overall health.”

If older people use technology to keep in touch with extended family and friends, that’s a double whammy. When my 84-year-old mother recently joined Instagram,
she not only expanded her grey matter but she also found an effective means of staying in touch with her grandchildren.
</item 71>

<item 72>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
With sharp fall post genericisation, drugs about to expire will be a major overhang for any company, without a portfolio in ramping up stages. Pipeline products
cannot really offset absence of products in ramp-up stage, as pipeline assets are given lower probabilities of success. Generally, Phase-I/II/III assets get
10/20/50 per cent probability of success.

So a good pharma stock should have low impact from expiries and fairly distributed pipeline. Along such lines, we earlier recommended Novo Nordisk (+140 per
cent since July-21) and Abbvie (+27 per cent since Oct-21). We reiterate the recommendation on two stocks which are now trading at 31 times and 12 times FY24
earnings.

Novo Nordisk, with sales ramp-up in weight loss, pill format and weekly injections of GLP-1RA, is well poised to grow even now.
</item 72>

<item 73>
We could end the AIDS epidemic in less than a decade. Here's how. (Live Science: The Most Interesting Articles, 2023-12-01T12:00:17+00:00)
Monica Gandhi , director of the University of California, San Francisco Center for AIDS Research and medical director of the HIV Clinic at San Francisco General
Hospital, told Live Science.

Today's standard treatment, combination antiretroviral therapy (ART), uses several drugs to disrupt HIV's ability to replicate and invade immune cells. Given as
daily pills or monthly or bimonthly injections , ART slashes the amount of HIV in a person's blood until it's undetectable. If maintained, "viral suppression"
extends a person's life span to about that of HIV-negative people and eliminates their chance of spreading HIV via sex .

"People living with HIV, on treatment and undetectable, are not infectious — full stop, end of statement — to their sexual partners," Dr. Raphael Landovitz ,
co-director of UCLA's Center for HIV Identification, Prevention, and Treatment Services, told Live Science.
</item 73>

<item 74>
We could end the AIDS epidemic in less than a decade. Here's how. (Live Science: The Most Interesting Articles, 2023-12-01T12:00:17+00:00)
Viral-load tests are expensive, though, so proxy measures — such as a urine test Gandhi and colleagues designed to track ART levels — could help fulfill the
same purpose cheaply.

In addition, an estimated 25% of people stop ART treatment, sometimes for six months or more, often because they face stigma, can't get to the clinic or can't
afford treatment. These individuals, many of whom come from vulnerable populations, represent a growing proportion of the AIDS cases seen in hospitals.

"That is preventable and avoidable and really represents a failure on many levels," Sharma told Live Science. "But the failure isn't really the drug itself."
It's a failure of the support system that could keep people on ART, she said.

Related: HIV may hide out in brain cells, ready to infect other organs

Success stories and further work

Despite the hurdles, some countries are well on their way to meeting UNAIDS' goals.
</item 74>

<item 75>
Could CRISPR cure HIV someday? (Live Science: The Most Interesting Articles, 2023-11-30T21:34:30+00:00)
There is no vaccine or easily accessible cure for HIV, although a handful of people have been effectively cured through intensive stem-cell transplants.

The EBT-101 trial "is an important step forward in the development of this technology to treat human disease and infection, including HIV," Thomas Hope , a
professor of cell and developmental biology at Northwestern University who was not involved in the work, told Live Science in an email.

But how likely is it, really, that we could use CRISPR to cure HIV someday?

Related: We could end the AIDS epidemic in less than a decade. Here's how.

How CRISPR could (theoretically) cure HIV

HIV infects immune cells that are normally used to fight infection in the virus's host. The virus uses an immune cell's machinery to insert its own DNA into the
host's genome, allowing the virus to replicate.
</item 75>

<item 76>
EU lawmakers bag late night deal on ‘global first’ AI rules (TechCrunch, 2023-12-09T02:28:09+00:00)
It also confirms the AI act will not apply to systems exclusively for military or defence purposes.

“Similarly, the agreement provides that the regulation would not apply to AI systems used for the sole purpose of research and innovation, or for people using
AI for non-professional reasons,” the Council added.

Civil society groups have reacted sceptically — raising concerns the agreed limitations on state agencies’ use of biometric identification technologies will not
go far enough to safeguard human rights. Digital rights group EDRi, which was among those pushing for a full ban on remote biometrics, said that whilst the deal
contains “some limited gains for human rights”, it looks like “a shell of the AI law Europe really needs”.

Real-time public facial recognition (RBI): disappointingly, but not surprisingly, member states resisted a full ban.
</item 76>

<item 77>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Truvada is the first approved PrEP (pre-exposure prophylaxis) treatment for those at risk of viral exposure. These work at very early stage of viral exposure
and have found high success when taken regularly in the pill form.

However, treatment resistance to ARTs from prior exposure is an increasing concern in HIV patients. Gilead’s Lenacapavir, approved last year, is a single-pill
treatment regimen for patients with multi-drug resistance to ART regimen. This formulation also addresses the pill burden with a single pill.

That said, by limiting viral replication, ARTs, by design, cannot cure or lead to remission of HIV. There is hope, though. By pinpointing a cohort of patients
whose viral load was under control with limited treatment, researchers have identified broadly neutralising antibodies or bNAbs as a potential cure for HIV.
Antibodies deal with viruses but fail to do so in HIV infection.
</item 77>

<item 78>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Oncology

From plain chemotherapy, to surgery, to radiation and now immunotherapy, cancer treatment has come a long way. Immunotherapy, as the name suggests, is a
pharmaceutical way of using the body’s immune system to eradicate cancer cells.

Pembrolizumab (Keytruda) approved in 2014 is the first major Monoclonal anti body or mAB from Merck. The product has raked in approvals for several cancers and
has generated $20 billion in sales in 2022. This works by helping T-cells find and attack cancer cells. The PD-1 protein on T-cells is deactivated by PD-L1
protein found on the surface of a cancerous cell.
</item 78>

<item 79>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
“Let’s make it super easy to deploy to individuals who need support,” Wilkins said. “And we provide de-identified aggregate data to understand how many patients
in the population are adhering [to their medications] and how many need intervention so they can understand patient behaviors at home. We charge a nominal
subscription fee for that.”

I asked about how the company safeguards personal data and received the following statement that’s worth reprinting in full:

“Protecting user privacy and ensuring data security are paramount for KEEP. We adhere to stringent data protection regulations such as HIPAA in the U.S. and
PIPEDA in Canada to safeguard customer information. All data transmitted through KEEP is encrypted both in transit and at rest, utilizing robust encryption
algorithms. Our platform employs multi-factor authentication, regular security audits, and penetration testing to protect against unauthorized access.
Furthermore, we conduct ongoing staff training and adhere to a strict privacy policy to ensure that all members of our team are vigilant and adhere to the
highest standards of data protection and software development including RBAC.
</item 79>

<item 80>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
Previous studies have supported this association between fasting and reduced Alzheimer’s risk.

Last year, a study led by the USC Leonard Davis School of Gerontology in Los Angeles also found that mice that followed a fasting diet showed lower levels of
"plaques and tangles" in the brain, reduced brain inflammation and better performance on cognitive tests.

"Cycles of a fasting-mimicking diet (FMD) had strong effects against Alzheimer’s symptoms in two different types of Alzheimer’s mouse models," the lead author
of that study, USC biogerontologist Dr. Valter Longo, told Fox News Digital.

"Fasting decreases pro-aging factors that are secreted after we eat, which can slow down the aging of the brain."

"In mice, the effects of FMD cycles were very strong and wide, meaning they affected both learning and memory and also Alzheimer’s pathology peptides/proteins
(amyloid and tau)."
</item 80>

<item 81>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Antibodies deal with viruses but fail to do so in HIV infection. By engineering bNAbs in a manner similar to mABs for cancer or vaccines (where antibody
reaction to neutered virus generates immune protection), HIV cure may be on the horizon.

Gilead’s several Phase-2 programmes with ART combination are in progress. Studies as recently as February 2023 presented proof of concept — 90 per cent
participants showed virological suppression at 26 weeks. Incidentally, Gilead’s Sovaldi and Harvoni were the first cures for Hepatitis C. The World Health
Organization (WHO) aims to eradicate the virus by 2030.

Alzheimer’s

The degenerative disease of the brain has proved to be a difficult challenge for pharmaceutical companies. Leqembi (lecanemab), developed by Eisai in
collaboration with Biogen, was the first and only approved drug for Alzheimer’s in July 2023.
</item 81>

<item 82>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
In the event MEPs got some bare bones detail.

Asked for a list of these contacts, the commissioner responded that she’d met with Google six times; Microsoft, Meta and TikTok three times each; twice with
Twitter (X); and once apiece with Apple and Amazon. She also said she’d met with the child safety organizations Thorn (twice) and Brave Movement (twice); and
with Tech Alliance and ICANN once apiece.

In wider responses related to concerns about how much commercial interest had influenced the Commission, Johansson highlighted her decision for the
CSAM-scanning proposal to be “technology neutral” — meaning the draft regulation does not support any specific tech solution — with the suggestion being EU
lawmakers had resisted lobbying by companies for a law that would explicitly favor their existing tech tools.

She also denied that only Thorn and Microsoft have technology “that is necessary for the scanning” — claiming that’s “absolutely not true”.

“There are no specific technologies mentioned [in the proposal] and I think this is an important part.
</item 82>

<item 83>
New Alzheimer’s drugs bring hope of slowing disease for UK patients (The Guardian, 2023-12-17T10:00:23+00:00)
“Meanwhile, we have got to get the NHS to a state where it is much more focused and better organised in getting better and earlier dementia diagnoses. That will
be crucial in our battle against the condition.”

Mummery agreed: “By the time you have dementia, you will have had Alzheimer’s disease developing in your brain for at least 20 years. Dementia is the latest
stage; we need to pick up signals much earlier. So we need to be thinking about how to diagnose people at the very earliest stages of disease, when they may
only have very, very subtle symptoms.

We are now exploring ways of helping drugs get into the brain much more efficiently, and that could have a major impact Cath Mummery

“Our current service isn’t good for doing that, and we need to develop brain health clinics where we can pinpoint the disease much earlier, then help to build
resilience against dementia in a patient when it is only in a very early stage.”
</item 83>

<item 84>
Robin Williams' drug addiction made him 'a monster': Friends recall depth of actor's cocaine use (FOX News - Entertainment, 2023-10-19T17:22:01+00:00)
Williams reportedly appeared tired while on set and didn't seem to be his usual self before he died by suicide on Aug. 11, 2014.

The comedian was diagnosed with the neurological disorder posthumously after an autopsy was performed. Lewy body dementia is the second most common type of
dementia after Alzheimer's. The disease affects brain regions involved in thinking, memory and movement, according to the Mayo Clinic.

The autopsy found no illegal drugs or traces of alcohol in Williams' system.

"The last time I saw Robin Williams, I hadn’t seen him for a few months, and he was thin, and he didn’t recognize my wife," Steven Pearl, a comedian and friend,
said during the documentary. "He hardly said a word. It took him a second to recognize me. I go, ‘Whoa, something’s wrong here.’ I didn't know what. Nobody
would really tell me. And then I never saw him again after that."

CLICK HERE TO GET THE FOX NEWS APP
</item 84>

<item 85>
We could end the AIDS epidemic in less than a decade. Here's how. (Live Science: The Most Interesting Articles, 2023-12-01T12:00:17+00:00)
But that doesn't mean the quest for an HIV vaccine or cure is any less important, even if neither is likely to materialize in the next seven years, Abdool Karim
said.

"We need to continue our investments to find a vaccine, to find a cure," she told Live Science. "Because that will then say, 'That's it.'"
</item 85>

<item 86>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
With frequent insulin injections being a primary complaint in diabetes treatment regimen, Novo Nordisk has also launched a pill version of its GLP-1RA,
Rybelsus.

HIV

From being a near-fatal prognosis, HIV is now a chronic condition with near-normal life expectancy. The first antiretroviral therapy (ART) started with
azidothymidine in the late 90s, which belongs to the nucleoside reverse transcriptase inhibitor (NRTI) class of medications. The current regimen is a
combination of NRTIs, nonnucleoside NRTIs (NNRTI), protease and integrase inhibitors and casts a heavy pill burden, apart from side effects. ART therapy is
focused on limiting viral replication at several levels of cell development. NNRTI and NRTI act at the cellular level, protease inhibitors work at the
maturation phase, integrase inhibitors at the integration phase of the viral lifecycle.
</item 86>

<item 87>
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
</item 87>

<item 88>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
One major limitation of the study is that it uses animal models that only represent certain aspects of disease and "do not present comorbidities or other
clinical diseases associated with aging, which are very common in Alzheimer’s patients," noted Desplats.

"Furthermore, the study was done under strictly controlled conditions that did not resemble the variety of people’s habits and environments," she added.

THE 8 BIGGEST ALZHEIMER’S DISEASE MYTHS — AND THE TRUTHS BEHIND THEM

The researchers hope that the public recognizes the importance of the circadian clock in regulating many aspects of health .

"Sustaining healthy sleep and eating habits that are more synchronized with the natural environment are vital in a society that is constantly exposed to food,
light and shift work," said Desplats.

Previous studies have supported this association between fasting and reduced Alzheimer’s risk.
</item 88>

<item 89>
Dangerous 'superbugs' are a growing threat, and antibiotics can't stop their rise. What can? (Live Science: The Most Interesting Articles,
2023-10-01T11:00:46+00:00)
As with CRISPR-less phage therapies, clinical trials are needed to determine the treatment's safety profile and appropriate dosing.

"I can see these [treatments] coming about in the five- to 10-year time frame," Beisel said.

Designer molecules to kill bacteria

Beyond phages and CRISPR, scientists are developing antibiotic alternatives that harness bacteria-slaying peptides — short chains of protein building blocks—
and enzymes, specialized proteins that jump-start chemical reactions. These molecules differ from antibiotics because they can kill a very narrow range of
bacteria by targeting bacterial proteins that cannot easily gain resistance to their attacks.

Lab-made molecules called peptide nucleic acids (PNAs) are some of the most promising candidates. These engineered molecules can be designed to block bacterial
cells from building essential proteins that are crucial to their survival. PNAs do this by latching onto specific mRNA, genetic molecules that carry the
instructions for building proteins from the cell's control center to its protein construction sites.
</item 89>

<item 90>
Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying to get some
sleep, basically' (Fortune, 2023-10-04T21:15:43+00:00)
Rigoberto Advincula, a materials chemist at Oak Ridge National Laboratory in Tennessee, said the work helped bridge the fields of physics and chemistry, adding:
“This technology is very easy to reproduce — that’s why it became so popular and so widespread.”

Today quantum dots are commonly used in electronics displays and biomedical imaging. The florescent quality of the particles allows researchers to track how
drugs are delivered within the human body, as well as to study the precise location and growth of a tumor, for example.WERE THE WINNERS ANNOUNCED PREMATURELY?

Swedish media reported hours before Wednesday’s announcement that the Royal Swedish Academy of Sciences had sent out a news release that identified Bawendi,
Brus and Ekimov as the latest Nobel laureates.

Public broadcaster SVT said the release said they were receiving the prize for the “discovery and synthesis of quantum dots.”
</item 90>

<item 91>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Another route of targeting cancer cells is CAR-T therapies. From the blood drawn from the patient, T-cells are isolated and collected. Chimeric antigen
receptors (CAR), which can affect cancer cells, are then induced in these T-cells. This is done by infecting them with a nullified virus that is engineered to
generate CARs. Such cells are cultured to multiply and then reinfused into the patient’s blood stream. For instance, leukemia and lymphoma cancers have CD-19
markers, which are targeted by the CAR-T cells and then they do their job of destroying the cancer cells. This segment has also witnessed significant M&A with
Celgene acquiring Juno Therapeutics for $9 billion and Gilead acquiring Kite Pharma for $12 billion.

These novel approaches may also address the shortcomings in hematological cancers (blood) which have not faced as much success as in solid cancers.
</item 91>

<item 92>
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
</item 92>

<item 93>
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
</item 93>

<item 94>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
Somehow, Keep Labs won an award. Eventually, someone at the CTIA noticed Keep Labs’ marketing and pulled the prize. This set off a firestorm, eventually leading
the CTIA to soften its stance on cannabis-adjacent products — after all, cannabis is legal in Nevada, where CES is held.

This experience has had a lasting affect on Keep Labs. Look at the website. Cannabis is not mentioned. The Keep is now marketed with the catch-all term
“medicine.”

“Cannabis is still there,” he said, noting that the company is still on the same mission of harm reduction. “Cannabis was a great way to start a conversation
because everyone wants to talk about cannabis, but no one wants to talk about getting high.”

By simply saying “medicine,” the company feels like it found a good middle ground with its messaging. As Wilkins told me, Google and Meta heavily restrict the
term “cannabis” in advertising, which limits the marketing reach of such devices as Keep.
</item 94>

<item 95>
5 myths about ketamine, the drug tied to Matthew Perry's death, according to doctors (FOX News - Health, 2023-12-19T01:50:33+00:00)
Myth No. 1: Ketamine is a new treatment

In reality, the drug has been used for depression, post-traumatic stress disorder and pain for more than 10 years, according to Dr. Patrick Sullivan, medical
director of Initia Nova Medical Solutions in New Jersey .

The FDA approved ketamine for anesthesia in both humans and animals since 1970, the doctor noted.

After successful clinical trials , the FDA approved the drug in 2019 as a medication for treatment-resistant depression.

OZEMPIC AND WEGOVY WEIGHT LOSS DRUGS COULD HELP REDUCE ALCOHOL USE DISORDER SYMPTOMS, STUDY SUGGESTS

"There are hundreds of studies showing it to be safe and effective in the outpatient setting," Sullivan told Fox News Digital.

Myth No. 2: Ketamine is powerfully addictive

Ketamine is "legally recognized as having the potential for abuse and for both psychological and physical dependence," according to the American Addiction
Centers website.
</item 95>

<item 96>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
At the time, the preorder noted that all sales were final, but the company reversed course and offered everyone a refund when COVID hit, and Keep Labs lost its
manufacturer. Philip said that only 5% of the preorders were canceled.

A time out due to COVID

The COVID-19 pandemic changed Keep Labs. The company was heading toward production when the pandemic hit. Nearly overnight, all of their manufacturing contracts
were canceled, leaving the preorders and the company up in the air.

“What the hell do we do now,” Wilkins said, adding that they took a step back and started talking to their preorder customers — all of them. For the next year,
the company spoke to two to three customers weekly about what made them preorder the device. “What we found was that a lot of people were buying [the Keep] for
medication tracking, and not for the primary use case of locking medication in a box.”

This critical feedback led to Wilkins stepping down as CEO. He brought on Jeff Wandzura to lead the company.
</item 96>

<item 97>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
The company has raised $2.18 million from venture capital sources, including StartUp Health’s Transformer Fund, Plug and Play Tech Center, Onbelay Capital and
001 Ventures.

Angels have helped Keep Labs along the way, too. The company’s advisory board includes former IBM Watson head Michael Rhodin.

“We’ve got a lot of contracts we’ll be announcing over the next several months, which is super exciting,” Wilkins said. “And then after that, it’s the launch of
our second-gen product, which is the same as the original, except it’s got a cooling device.”

He explained that nearly 50% of the drugs in the FDA pipeline require cooling: “Ozempic is a great example, and people are keeping it in their fridge, next to
their butter, and we’ve heard from customers and enterprise partners that [adding cooling] could be a huge win.”

Until then, the company’s first-generation product is available from Keep Labs’ website. It comes in black and white and costs $299.
</item 97>

<item 98>
Dangerous 'superbugs' are a growing threat, and antibiotics can't stop their rise. What can? (Live Science: The Most Interesting Articles,
2023-10-01T11:00:46+00:00)
(Image credit: Centers for Disease Control and Prevention. Adapted by Live Science from the CDC's "Select Germs Showing Resistance Over Time" Fact Sheet.)

So some scientists are looking beyond traditional antibiotics for new weapons that won't fuel the rise of superbugs. Their emerging arsenal features viruses
that kill bacteria; CRISPR; and microbe-slaying molecules. They hope that these experimental treatments, some of which have been tested in patients, will kill
superbugs without promoting resistance.

"The vision, for me, is that we move beyond antibiotics and really just see a much broader palate of options," Chase Beisel, leader of the RNA synthetic biology
research group at the Helmholtz Institute for RNA-based Infection Research in Germany, told Live Science.

But until these new therapeutics are ready for prime time, the world needs to curtail its overuse and misuse of antibiotics, which experts say is speeding up
the rate at which these lifesaving drugs become obsolete.
</item 98>

<item 99>
We could end the AIDS epidemic in less than a decade. Here's how. (Live Science: The Most Interesting Articles, 2023-12-01T12:00:17+00:00)
Eastern Europe and Central Asia also lag far behind, with just 51% of people with HIV getting ART and less than half being virally suppressed.

Related: Oldest 'nearly complete' HIV genome found in forgotten tissue sample from 1966

Beyond 2030

We face many obstacles on the road to ending the AIDS epidemic — but we do hold all of the tools to get there, Abdool Karim, Sharma, Gandhi and Landovitz
agreed. By using those tools effectively, we could begin to meaningfully drive the number of new HIV infections toward zero. At that point, HIV would become a
manageable, chronic disease of the elderly.

Already, about a quarter of people with HIV worldwide, and about half of adults with HIV in Western and Central Europe and North America, are at least 50 years
old. "They're growing older with HIV; they're not dying from HIV or AIDS," said Sharma, whose research focuses on aging populations with HIV.
</item 99>

<item 100>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
During prolonged periods of fasting, cells undergo a process called autophagy, which involves removing and recycling damaged cellular components, Antoun said.

CLICK HERE TO GET THE FOX NEWS APP

"This process is essential for maintaining proper cellular function and can help protect the brain from neurodegenerative diseases such as Alzheimer’s," he
explained.

More than six million Americans of all ages have Alzheimer's, and every 67 seconds, someone in America develops the disease, according to the Alzheimer’s
Association.
</item 100>
=== END ITEM id=f9d61621ee2b477f ===
